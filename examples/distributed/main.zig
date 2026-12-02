//! Multi-process smoke test: joins a job, exercises the coordination service,
//! then runs a cross-process all-reduce and checks its result on every process.
//!
//!   bazel run --@zml//platforms:cuda=true //examples/distributed -- \
//!       --coordinator=10.0.0.1:18476 --process-index=0 --process-count=2

const std = @import("std");

const zml = @import("zml");

const log = std.log.scoped(.distributed);

const batch_per_process = 4;
const features = 8;

const Model = struct {
    pub fn forward(_: Model, x: zml.Tensor) zml.Tensor {
        return x.sum(.batch).withPartitioning(.dp, .{ .batch = .replicated, .feature = .replicated });
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var coordinator: ?std.Io.net.IpAddress = null;
    var process_index: ?usize = null;
    var process_count: ?usize = null;
    var it = init.minimal.args.iterate();
    _ = it.skip();
    while (it.next()) |arg| {
        if (std.mem.startsWith(u8, arg, "--coordinator=")) {
            coordinator = try .parseLiteral(arg["--coordinator=".len..]);
        } else if (std.mem.startsWith(u8, arg, "--process-index=")) {
            process_index = try std.fmt.parseInt(usize, arg["--process-index=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--process-count=")) {
            process_count = try std.fmt.parseInt(usize, arg["--process-count=".len..], 10);
        } else {
            log.err("unknown argument {s}", .{arg});
            return error.UnknownArgument;
        }
    }

    const target: zml.Target = if (zml.Target.isEnabled(.rocm)) .rocm else .cuda;
    const distributed: *zml.Distributed = try .init(allocator, io, target, .{
        .coordinator_address = coordinator orelse return error.MissingCoordinator,
        .process_index = process_index orelse return error.MissingProcessIndex,
        .process_count = process_count orelse return error.MissingProcessCount,
    }, .{});
    defer distributed.deinit();
    const index = distributed.processIndex();
    const count = distributed.processCount();
    const platform = distributed.platform;
    log.info("process {}/{} joined\n{f}", .{ index, count, platform.fmtVerbose() });

    try checkControlPlane(allocator, io, distributed);
    try checkAllReduce(allocator, io, platform, count);

    try distributed.barrier("done");
    log.info("process {}/{}: all checks passed", .{ index, count });
}

fn checkControlPlane(allocator: std.mem.Allocator, io: std.Io, distributed: *zml.Distributed) !void {
    const index = distributed.processIndex();
    var buf: [64]u8 = undefined;
    var value_buf: [32]u8 = undefined;
    try distributed.put(try std.fmt.bufPrint(&buf, "example/hello/{}", .{index}), try std.fmt.bufPrint(&value_buf, "from {}", .{index}));
    for (0..distributed.processCount()) |other| {
        const value = try distributed.get(allocator, try std.fmt.bufPrint(&buf, "example/hello/{}", .{other}), .fromSeconds(30));
        defer allocator.free(value);
        var expected_buf: [32]u8 = undefined;
        if (!std.mem.eql(u8, value, try std.fmt.bufPrint(&expected_buf, "from {}", .{other}))) return error.UnexpectedValue;
    }
    try distributed.barrier("hello");
    try distributed.consensus("agree", "same everywhere");

    // Same name every iteration: generations keep the barriers apart.
    try distributed.barrier("warmup");
    const rounds = 1000;
    var samples: [rounds]i64 = undefined;
    for (&samples) |*sample| {
        const start: std.Io.Timestamp = .now(io, .awake);
        try distributed.barrier("round");
        sample.* = start.durationTo(.now(io, .awake)).toMicroseconds();
    }
    std.mem.sort(i64, &samples, {}, std.sort.asc(i64));
    log.info("process {}: control plane ok, barrier us p50 {} p90 {} p99 {} max {}", .{
        index, samples[rounds / 2], samples[rounds * 9 / 10], samples[rounds * 99 / 100], samples[rounds - 1],
    });
}

fn checkAllReduce(allocator: std.mem.Allocator, io: std.Io, platform: *zml.Platform, process_count: usize) !void {
    const mesh = try platform.registerMesh("dp", .mesh(.{ .data = .low_bandwidth }));
    const batch = batch_per_process * process_count;
    const input_shape = zml.Shape.init(.{ .batch = batch, .feature = features }, .f32)
        .withPartitioning(mesh, .{ .batch = .data, .feature = .replicated });

    var exe = try platform.compile(allocator, io, Model{}, .forward, .{zml.Tensor.fromShape(input_shape)}, .{ .meshes = &.{mesh} });
    defer exe.deinit();

    // x[b, f] = b * features + f, so sum over b of x[b, f] = features * batch * (batch - 1) / 2 + batch * f.
    var input_slice: zml.Slice = try .alloc(allocator, input_shape);
    defer input_slice.free(allocator);
    for (input_slice.items(f32), 0..) |*x, i| x.* = @floatFromInt(i);
    var input = try zml.Buffer.fromSlice(io, platform, input_slice);
    defer input.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    var results = try exe.results(allocator);
    defer results.deinit(allocator);
    args.set(.{input});
    exe.call(io, args, &results, .{});
    var out = results.get(zml.Buffer);
    defer out.deinit();

    const out_slice = try out.toSliceAlloc(allocator, io);
    defer out_slice.free(allocator);
    for (out_slice.items(f32), 0..) |got, f| {
        const expected: f32 = @floatFromInt(features * batch * (batch - 1) / 2 + batch * f);
        if (got != expected) {
            log.err("all-reduce mismatch at feature {}: got {d}, expected {d}", .{ f, got, expected });
            return error.AllReduceMismatch;
        }
    }
    log.info("all-reduce ok over {} processes: {any}", .{ process_count, out_slice.items(f32) });
}
