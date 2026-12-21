"""Run the NemoChonk packet and embedding helpers on CPU without weights."""

from pathlib import Path
import struct
import subprocess


program = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program"
module = (program / "llm.loom").read_text().split("kernel.def", 1)[0]
# Specialize the static access bounds for the small test buffers.
module = module.replace("262144", "14").replace("262143", "13")
module = module.replace("%pos = index.cast %offset32", """%bounded = scalar.assume %offset32 [range(%offset32, 1, 96)] : i32
      %pos = index.cast %bounded""")

# Two live rows (image, IMG_END), then padding with a stale feature offset.
# VPF packs records separately from the original projected rows.
fixtures = {
    "mixed": struct.pack("<4i", 1, 2, 1, 2),
    "plain": struct.pack("<4i", 1, 2, 0, 2),
    "packet": b"".join(struct.pack("<ii24x", t, off) for t, off in
                       [(0, 96), (13, 96), (0, 123456789)]),
    "features": bytes(96 + 3071 * 4) + struct.pack("<f", 1.001),
    "table": bytes(13 * 6144 + 3071 * 2) + struct.pack("<H", 0x4000),
    "text": struct.pack("<2i56x", 0, 13),
}
for name, data in fixtures.items():
    module += f'global.rodata.def @{name} = bytes("{data.hex()}")\n'
module += """
func.def public @sample() -> (f32, f32, f32, f32) {
  %mixed = global.load @mixed : buffer
  %plain = global.load @plain : buffer
  %packet = global.load @packet : buffer
  %features = global.load @features : buffer
  %table = global.load @table : buffer
  %text = global.load @text : buffer
  %a = index.constant 0 : index
  %b = index.constant 1 : index
  %c = index.constant 2 : index
  %col = index.constant 3071 : index
  %image = func.call @pixtral_embed(%mixed, %packet, %features, %table, %a, %col) : (buffer, buffer, buffer, buffer, index, index) -> (f32)
  %end = func.call @pixtral_embed(%mixed, %packet, %features, %table, %b, %col) : (buffer, buffer, buffer, buffer, index, index) -> (f32)
  %pad = func.call @pixtral_embed(%mixed, %packet, %features, %table, %c, %col) : (buffer, buffer, buffer, buffer, index, index) -> (f32)
  %word = func.call @pixtral_embed(%plain, %text, %features, %table, %b, %col) : (buffer, buffer, buffer, buffer, index, index) -> (f32)
  func.return %image, %end, %pad, %word : f32, f32, f32, f32
}

check.case public @mixed_packet {
  %image, %end, %pad, %word = func.call @sample() : () -> (f32, f32, f32, f32)
  %zero = check.literal value(0.0) : f32
  %one = check.literal value(1.0) : f32
  %two = check.literal value(2.0) : f32
  check.expect.equal actual(%image) expected(%one) : f32
  check.expect.equal actual(%end) expected(%two) : f32
  check.expect.equal actual(%pad) expected(%zero) : f32
  check.expect.equal actual(%word) expected(%two) : f32
  check.return
}
"""
subprocess.run(["loom-test", "-"], input=module, text=True, check=True)

# A speculative span adds one placeholder before the image. Its record
# moves, but the feature offset stays relative to the original allocation.
control = (program / "control.loom").read_text()
for name, words in {
    "parts": [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    "frames": [29, 55, 0, 0],
    "plan": [2, 0, 0, 0, 0, 1, 1, 1, 0, 2, 0, 0, 1, 1, 2, 0, 0, 0],
    "inputs": [42, 0, 13],
    "media": [1, 0, 256, 12288, 0, 0, 0],
}.items():
    data = struct.pack(f"<{len(words)}i", *words)
    control += f'\nglobal.rodata.def @test_{name} = bytes("{data.hex()}")\n'
control += """
check.case public @image_history_limits {
  %count, %bytes, %width, %height, %pixels = func.call @chat_image_limits() : () -> (i64, i64, i64, i64, i64)
  %history = check.literal value(32) : i64
  %budget = check.literal value(67108864) : i64
  %side = check.literal value(4096) : i64
  %area = check.literal value(16777216) : i64
  check.expect.equal actual(%count) expected(%history) : i64
  check.expect.equal actual(%bytes) expected(%budget) : i64
  check.expect.equal actual(%width) expected(%side) : i64
  check.expect.equal actual(%height) expected(%side) : i64
  check.expect.equal actual(%pixels) expected(%area) : i64
  check.return
}
func.def public @test_grid() -> (i32, i32, i32) {
  %content = global.load @user : buffer
  %parts = global.load @test_parts : buffer
  %frames = global.load @test_frames : buffer
  %two = scalar.constant 2 : i64
  %text, %plan, %count = func.call @vision_content(%content, %parts, %frames, %two) : (buffer, buffer, buffer, i64) -> (buffer, buffer, i64)
  %prefix = global.load @m_inst_open : buffer
  func.call @vision_shift(%prefix, %plan, %count) : (buffer, buffer, i64)
  %o = index.constant 0 : offset
  %record = buffer.view %plan[%o] : buffer -> view<9xi32>
  %offset = view.load %record[2] : view<9xi32> -> i32
  %rows = view.load %record[4] : view<9xi32> -> i32
  %width = view.load %record[7] : view<9xi32> -> i32
  func.return %offset, %rows, %width : i32, i32, i32
}
check.case public @image_grid {
  %offset, %rows, %width = func.call @test_grid() : () -> (i32, i32, i32)
  %start = check.literal value(7) : i32
  %six = check.literal value(6) : i32
  %size = check.literal value(56) : i32
  check.expect.equal actual(%offset) expected(%start) : i32
  check.expect.equal actual(%rows) expected(%six) : i32
  check.expect.equal actual(%width) expected(%size) : i32
  check.return
}
func.def public @test_packet() -> (i32, i32, i32, i32) {
  %plan = global.load @test_plan : buffer
  %inputs = global.load @test_inputs : buffer
  %media = global.load @test_media : buffer
  %o = index.constant 0 : offset
  %size = index.constant 2048 : offset
  %state = buffer.alloca<private> align(8) %size : buffer
  %meta = buffer.alloca<private> align(8) %size : buffer
  %tokens = buffer.alloca<private> align(8) %size : buffer
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %two = scalar.constant 2 : i32
  %three = scalar.constant 3 : i32
  %four = scalar.constant 4 : i32
  %n, %transfers, %start, %len = func.call @encode_epoch(%state, %plan, %inputs, %media, %two, %zero, %three, %one, %zero, %four, %zero, %two, %meta, %tokens) : (buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)
  %header = buffer.view %meta[%o] : buffer -> view<4xi32>
  %records = buffer.view %tokens[%o] : buffer -> view<4x8xi32>
  %flag = view.load %header[2] : view<4xi32> -> i32
  %count = view.load %header[3] : view<4xi32> -> i32
  %offset = view.load %records[2, 1] : view<4x8xi32> -> i32
  %end = view.load %records[3, 0] : view<4x8xi32> -> i32
  func.return %flag, %count, %offset, %end : i32, i32, i32, i32
}
check.case public @packet_layout {
  %flag, %count, %offset, %end = func.call @test_packet() : () -> (i32, i32, i32, i32)
  %one = check.literal value(1) : i32
  %four = check.literal value(4) : i32
  %base = check.literal value(256) : i32
  %last = check.literal value(13) : i32
  check.expect.equal actual(%flag) expected(%one) : i32
  check.expect.equal actual(%count) expected(%four) : i32
  check.expect.equal actual(%offset) expected(%base) : i32
  check.expect.equal actual(%end) expected(%last) : i32
  check.return
}
"""
subprocess.run(["loom-test", "-"], input=control, text=True, check=True)
