from pathlib import Path

src = Path("/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4/oolong2.txt")
out_dir = Path("/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4")

text = src.read_text(encoding="utf-8")
lines = text.splitlines()  # 用换行符分割成行（保留空行）

n_chunks = 10
chunk_size = (len(lines) + n_chunks - 1) // n_chunks  # 向上取整，最后一个可能更少

for i in range(n_chunks):
    start = i * chunk_size
    end = min((i + 1) * chunk_size, len(lines))
    chunk_lines = lines[start:end]

    out_path = out_dir / f"{src.stem}_chunk_{i+1:02d}.txt"
    out_path.write_text("\n".join(chunk_lines) + ("\n" if chunk_lines else ""), encoding="utf-8")

print(f"Total lines: {len(lines)}")
print(f"Wrote {n_chunks} chunks to: {out_dir}")
