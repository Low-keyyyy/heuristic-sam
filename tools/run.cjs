const fs = require("node:fs")
const segment = new Function(fs.readFileSync(process.argv[2], "utf8") + ";return segment")()
const clicks = process.argv.slice(3).map(Number)
const pointCount = Math.max(...clicks)

function readExact(size) {
  const buffer = Buffer.alloc(size)
  for (let offset = 0; offset < size; ) {
    const bytes = fs.readSync(0, buffer, offset, size - offset)
    if (!bytes) {
      if (offset) throw new Error("Incomplete input")
      process.exit(0)
    }
    offset += bytes
  }
  return buffer
}

// Little-endian uint32 dimensions and click triples, followed by RGBA bytes.
for (;;) {
  const header = readExact(4 * (2 + 3 * pointCount))
  const width = header.readUInt32LE(0)
  const height = header.readUInt32LE(4)
  const points = Array.from({ length: pointCount }, (_, i) =>
    [0, 1, 2].map(j => header.readUInt32LE(8 + 12 * i + 4 * j)),
  )
  const pixels = readExact(width * height * 4)
  for (const n of clicks) {
    const mask = segment(pixels, width, height, points.slice(0, n))
    let offset = 0
    while (offset < mask.length) offset += fs.writeSync(1, mask, offset, mask.length - offset)
  }
}
