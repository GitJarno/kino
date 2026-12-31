"""Independently reconstruct the alpha plane and complete WebP from a KNA1 file."""
from bisect import bisect_right
from hashlib import sha256
import struct
import sys
import json
import zlib


class Invalid(Exception):
    pass


def require(condition):
    if not condition:
        raise Invalid()


class Bytes:
    def __init__(self, source):
        self.pos = 0
        self.source = source

    def take(self, n):
        p = self.pos
        self.pos += n
        require(self.pos <= len(self.source))
        return self.source[p:self.pos]

    def read(self, n):
        return int.from_bytes(self.take(n), "little")

    def end(self):
        require(self.pos == len(self.source))


def fields(seq):
    return sum(int(bit) * 2 ** j for j, bit in enumerate(seq))


def decode_classes(section, w, h, block, classes, high):
    remaining = 2 ** 32 - 1
    code = int.from_bytes(section.take(5), "big")
    require(code < remaining)
    model = {}

    def decide(index, first):
        nonlocal code, remaining
        p, uses = model.get(index, (first, 0))
        cut = remaining // 4096 * p
        yes = code < cut
        if yes:
            remaining = cut
        else:
            remaining -= cut
            code -= cut
        if remaining < 2 ** 24:
            n = 2 if remaining < 16 else 1
            remaining *= 256 ** n
            code = code * 256 ** n + int.from_bytes(section.take(n), "big")
        divisor = 2 if uses < 2 else 4 if uses < 5 else 8 if uses < 10 else 32
        p += (4096 - p) // divisor if yes else -(p // divisor)
        model[index] = p, uses + 1
        return yes

    for j, row in enumerate(block):
        for i in range(len(row)):
            left = row[i-1] if i else 0
            above = block[j-1][i] if j else 0
            address = 3 * left + above
            if decide(address, 2048):
                kind = 0
            elif high and decide(address + 9, 2048):
                kind = 2
            else:
                kind = 1
            row[i] = kind
    model.clear()
    priors = (136, 896, 2048, 3200, 3960)
    for y in range(2, h + 2):
        here, up, prev = classes[y], classes[y-1], classes[y-2]
        for x in range(3, w + 3):
            kind = block[(y-2)//8][(x-3)//8]
            if kind == 1:
                neighbors = (here[x-1], here[x-2], here[x-3], up[x], up[x-1], up[x+1],
                             up[x-2], up[x+2], prev[x], prev[x-1], prev[x+1])
                order = (0,) if not high else (2, 0) if here[x-1] == up[x] == 2 else (0, 2)
                for value in order:
                    key = fields([n == value for n in neighbors]
                                 + [neighbors[k] == 2 - value for k in (0, 3, 5)] + [value == 2])
                    prior = priors[sum(neighbors[k] == value for k in (0, 3, 4, 5))]
                    if decide(key, prior):
                        kind = value
                        break
            here[x] = kind
    require(code == 0)
    section.end()


class Reader:
    def __init__(self, data):
        self.data = data
        k = data.read(1)
        require(1 <= k <= 32)
        self.map, self.tables = [], []
        while len(self.map) < 288:
            extra, idx = divmod(data.read(1), 32)
            require(idx < k)
            self.map.extend([idx] * (extra + 1))
        require(len(self.map) == 288)
        for _ in range(k):
            mask = data.read(4)
            require(mask)
            tokens = [j for j in range(32) if mask & 2**j]
            cdf = [0]
            for _ in tokens[:-1]:
                n = data.read(1)
                if n >= 128:
                    q = data.read(1)
                    require(q > 0)
                    n += 128 * (q - 1)
                cdf.append(cdf[-1] + n + 1)
                require(cdf[-1] < 4096)
            cdf.append(4096)
            self.tables.append((tokens, cdf))
        self.state = data.read(4)
        require(self.state >= 65536)

    def fill(self):
        if self.state < 65536:
            self.state = 65536 * self.state + self.data.read(2)

    def residual(self, context):
        symbols, boundaries = self.tables[self.map[context]]
        whole, fraction = divmod(self.state, 4096)
        k = bisect_right(boundaries, fraction) - 1
        a, b = boundaries[k:k+2]
        self.state = (b-a) * whole + fraction - a
        self.fill()
        t = symbols[k]
        if t < 16:
            return t
        q, r = divmod(t, 4)
        scale = 2 ** (q - 2)
        self.state, low = divmod(self.state, scale)
        self.fill()
        return (r + 4) * scale + low


def cardinal(c, y, x):
    return c[y][x-1], c[y][x+1], c[y-1][x], c[y+1][x]


def decode(raw, w, h):
    require(1 <= w <= 8192 and 1 <= h <= 8192 and w*h <= 8388608)
    require(53 <= len(raw) <= 2422 + 12*w*h)
    reader = Bytes(raw)
    require(reader.take(2) == b"NF" and reader.read(2) == w and reader.read(2) == h)
    mask, high = reader.read(1), reader.read(1)
    require(mask in (0, 1) and (not high or (mask and high >= 128)))
    c = [bytearray(w+6) for _ in range(h+4)]
    blocks = [bytearray([1]*((w+7)//8)) for _ in range((h+7)//8)]
    if mask:
        decode_classes(Bytes(reader.take(reader.read(4))), w, h, blocks, c, high)
    else:
        for y in range(2, h+2):
            c[y][3:w+3] = bytes([1])*w
    decoder = Reader(reader)
    values = [v for v in range(256) if not mask or v not in (0, high)]
    bound = len(values)-1
    history = {}
    bias = 0
    neighbors = [[(0,) * 8]*(w+6) for _ in range(2)]
    errors = [bytearray(w+6) for _ in range(2)]
    alpha = [bytearray(w+6) for _ in range(h+4)]
    for y in range(2, h+2):
        for x in range(3, w+3):
            here = errors[y%2]
            prev = errors[1-y%2]
            if c[y][x] != 1:
                alpha[y][x] = high if c[y][x] == 2 else 0
                if blocks[(y-2)//8][(x-3)//8] == 1:
                    here[x] = 0
                continue
            l, t, d, r = alpha[y][x-1], alpha[y-1][x], alpha[y-1][x-1], alpha[y-1][x+1]
            med = sorted([l, t, l+t-d])[1]
            ca = cardinal(c, y, x)
            edge = int(0 in ca) + 2*int(2 in ca)
            if edge:
                pattern = ca + (c[y-1][x-1], c[y-1][x+1], c[y+1][x-1], c[y+1][x+1])
                neighbors[y%2][x] = pattern
                average, uses = history.get(pattern, (16 * [0, 2, high-2, med][edge], 0))
                best = 5
                base = linear = med
                for di, dj in [(-1,0), (0,-1), (-1,-1), (1,-1)]:
                    a, b = x+di, y+dj
                    if c[b][a] != 1:
                        continue
                    cost = sum(p != q for p,q in zip(ca, cardinal(c,b,a)))
                    if neighbors[b%2][a] == pattern:
                        cost = 0
                    if cost < best:
                        best = cost
                        base = linear = alpha[b][a]
                        if best <= 1 and c[b+dj][a+di] == 1:
                            linear = min(254, max(1, 2*base-alpha[b+dj][a+di]))
                if best == 0:
                    p = 10*base + 6*linear
                elif best == 1:
                    p = (32*base + 16*linear + average)//4 if uses else 8*(base+linear)
                elif best == 2:
                    p = (80*base + 3*average)//8 if uses else 16*base
                else:
                    p = average
            else:
                spread = max(l,t,d,r) - min(l,t,d,r)
                lowpass = 4*(l+t) + 2*(d+r) + alpha[y][x-2] + sum(alpha[y-2][x-1:x+2])
                p = 16*med
                if spread <= 6:
                    p = (p+3*lowpass)//4 if bias >= 0 else (3*p+lowpass)//4
            rounded = min(255, max(0, (p+8)//16))
            center = max(0, bisect_right(values, rounded)-1)
            frac = p-16*values[center]
            near = min(center, bound-center)
            if edge:
                match = 0 if best == 0 else 1 if best <= 2 else 2 if uses else 3
                category = 12 + ((edge-1)*4 + match)*3 + bisect_right((3,15), near)
            else:
                category = (3*bool(rounded) + bisect_right((1,3), spread))*2 + (abs(frac) >= 3)
            err = max(here[x-1], prev[x], (prev[x-1]+prev[x+1])//2)
            z = decoder.residual(category*6 + bisect_right((1,2,5,16,48), err))
            require(z <= bound)
            signed = (z+1)//2 if z % 2 else -z//2
            delta = -signed if frac < 0 else signed
            if z > 2 * near:
                delta = (z - center) if center == near else (bound-center-z)
            value = values[center+delta]
            alpha[y][x] = value
            here[x] = abs(delta)
            if edge:
                weight = 1 if not uses else 2 if uses < 2 else 4 if uses < 5 else 8
                average += (16*value-average)//weight
                history[pattern] = (average, uses+1)
            else:
                bias = bias*7//8 + 16*abs(value-med) - abs(16*value-lowpass)
    require(decoder.state == 65536)
    reader.end()
    return b"".join(row[3:w+3] for row in alpha[2:h+2])


def decode_file(source):
    header = source.read(20)
    require(len(header) == 20)
    magic, w, h, n, f, checksum = struct.unpack("<4sHHIII", header)
    require(magic == b"KNA1" and 1 <= w <= 8192 and 1 <= h <= 8192 and w*h <= 8388608)
    require(53 <= n <= min(2*w*h + 65536, 12*w*h + 2422) and 11 <= f <= 2*w*h + 65536)
    mask, frame = source.read(n), source.read(f)
    require(len(mask) == n and len(frame) == f and not source.read(1))
    require(zlib.adler32(frame, zlib.adler32(mask, zlib.adler32(header[:16]))) == checksum)
    tag = int.from_bytes(frame[:3], "little")
    require(tag & 25 == 16 and 0 < tag >> 5 <= f - 10)
    require(frame[3:10] == b"\x9d\x01\x2a" + struct.pack("<HH", w, h))
    alpha = decode(mask, w, h)

    def chunk(name, body):
        return name + struct.pack("<I", len(body)) + body + bytes(len(body) % 2)

    extended = struct.pack("<I", 16) + (w-1).to_bytes(3, "little") + (h-1).to_bytes(3, "little")
    webp = chunk(b"RIFF", b"WEBP" + chunk(b"VP8X", extended)
                 + chunk(b"ALPH", b"\0" + alpha) + chunk(b"VP8 ", frame))
    return alpha, webp


if __name__ == "__main__":
    alpha, webp = decode_file(sys.stdin.buffer)
    if sys.argv[1:] == ["--json"]:
        print(json.dumps({"alpha": sha256(alpha).hexdigest(), "webp": sha256(webp).hexdigest()}))
    elif len(sys.argv) == 1:
        print(sha256(alpha).hexdigest())
    else:
        raise SystemExit("usage: alpha_reference.py [--json] < input.kino")
