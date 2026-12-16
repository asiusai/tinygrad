# Minimal pure-Python Hexagon ELF32 (.o -> .so) shared object linker.
# Used by DSPCompiler when ld.lld is unavailable (for example, on-device Dragon Q6A with clang only).
from __future__ import annotations
import struct
from tinygrad.helpers import round_up

ET_DYN, EM_HEXAGON = 3, 164
PT_LOAD, PT_DYNAMIC = 1, 2
PF_X, PF_W, PF_R = 1, 2, 4
SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_HASH, SHT_DYNAMIC, SHT_NOBITS, SHT_DYNSYM = 0, 1, 2, 3, 4, 5, 6, 8, 11
SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR = 1, 2, 4
STB_LOCAL, STB_GLOBAL, STB_WEAK = 0, 1, 2
SHN_UNDEF, SHN_ABS, SHN_COMMON = 0, 0xfff1, 0xfff2
DT_NULL, DT_PLTRELSZ, DT_PLTGOT, DT_HASH, DT_STRTAB, DT_SYMTAB, DT_RELA, DT_RELASZ, DT_RELAENT, DT_STRSZ, DT_SYMENT, DT_PLTREL, DT_JMPREL = \
  0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 23

# Hexagon relocation types (official LLVM BinaryFormat/ELFRelocs/Hexagon.def)
R_HEX_B22_PCREL, R_HEX_B15_PCREL, R_HEX_B7_PCREL, R_HEX_32 = 1, 2, 3, 6
R_HEX_B13_PCREL, R_HEX_B9_PCREL = 14, 15
R_HEX_B32_PCREL_X, R_HEX_32_6_X = 16, 17
R_HEX_B22_PCREL_X, R_HEX_B15_PCREL_X, R_HEX_B13_PCREL_X, R_HEX_B9_PCREL_X, R_HEX_B7_PCREL_X = 18, 19, 20, 21, 22
R_HEX_16_X, R_HEX_12_X, R_HEX_11_X, R_HEX_10_X, R_HEX_9_X, R_HEX_8_X, R_HEX_7_X, R_HEX_6_X = 23, 24, 25, 26, 27, 28, 29, 30
R_HEX_32_PCREL = 31
R_HEX_GLOB_DAT, R_HEX_JMP_SLOT, R_HEX_RELATIVE = 33, 34, 35
R_HEX_PLT_B22_PCREL = 36
R_HEX_6_PCREL_X = 65
R_HEX_GOTREL_32_6_X, R_HEX_GOTREL_16_X, R_HEX_GOTREL_11_X = 66, 67, 68
R_HEX_GOT_32_6_X, R_HEX_GOT_16_X, R_HEX_GOT_11_X = 69, 70, 71

def _apply_mask(mask:int, data:int) -> int:
  out, bit = 0, 0
  for i in range(32):
    if (mask >> i) & 1:
      if (data >> bit) & 1: out |= 1 << i
      bit += 1
  return out

def _find_mask_r6(insn:int) -> int:
  # Matches LLVM lld/ELF/Arch/Hexagon.cpp findMaskR6()
  if (insn & 0xe0000000) == 0x20000000: return 0x00000000  # duplex not expected for R_HEX_6_PCREL_X
  if (insn & 0xf8000000) == 0x38000000: return 0x000007e0
  if (insn & 0xf0000000) == 0x40000000: return 0x00001f80
  if (insn & 0xf8000000) == 0x68000000: return 0x00001f80  # rX = add(pc, ##imm)
  if (insn & 0xf8000000) == 0x70000000: return 0x00001f80
  if (insn & 0xf8000000) == 0x78000000: return 0x00001f80
  if (insn & 0xf8000000) == 0xa0000000: return 0x0000003f
  if (insn & 0xf8000000) == 0xa8000000: return 0x00001f80
  if (insn & 0xf0000000) == 0xb0000000: return 0x00001f80
  if (insn & 0xf0000000) == 0xd0000000: return 0x00001f80
  return 0x00001f80

def _find_mask_r11(insn:int) -> int:
  if (insn & 0xf0000000) == 0xa0000000: return 0x060020ff  # store mem*(rX+#u6)
  return 0x06003fe0  # load mem*(rX+#u6) / add

def _find_mask_r16(insn:int) -> int:
  if (insn & 0xf0000000) == 0x40000000: return 0x0000207f
  if (insn & 0xf8000000) == 0x78000000: return 0x00df3fe0
  if (insn & 0xf8000000) == 0xb0000000: return 0x0fe03fe0
  return 0x00003fe0

def _elf_hash(name:bytes) -> int:
  h = 0
  for b in name:
    h = ((h << 4) + b) & 0xffffffff
    g = h & 0xf0000000
    if g: h ^= g >> 24
    h &= ~g & 0xffffffff
  return h

def _build_sysv_hash(names:list[bytes]) -> bytes:
  nbucket = max(1, len(names))
  nchain = len(names)
  buckets, chains = [0] * nbucket, [0] * nchain
  for i in range(1, nchain):
    b = _elf_hash(names[i]) % nbucket
    chains[i] = buckets[b]
    buckets[b] = i
  return struct.pack(f"<II{nbucket}I{nchain}I", nbucket, nchain, *buckets, *chains)

def link_hexagon_so(obj:bytes, e_flags:int=0x68) -> bytes:
  """Link a single relocatable Hexagon ELF32 -fPIC .o into a 3-PHDR SysV .so accepted by FastRPC rtld."""
  assert obj[:4] == b"\x7fELF" and obj[4] == 1 and obj[5] == 1, "expected 32-bit little-endian ELF"
  e_shoff, e_flags_in, _, _, _, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<IIHHHHHH", obj, 32)
  e_flags_in = e_flags_in or e_flags
  shs = [struct.unpack_from("<10I", obj, e_shoff + i * e_shentsize) for i in range(e_shnum)]
  shstr = obj[shs[e_shstrndx][4]:shs[e_shstrndx][4] + shs[e_shstrndx][5]]
  def sname(i:int) -> str:
    o = shs[i][0]
    return shstr[o:shstr.index(0, o)].decode()

  # Parse symbol table
  sym_idx = next(i for i, s in enumerate(shs) if s[1] == SHT_SYMTAB)
  sym_sh, str_sh = shs[sym_idx], shs[shs[sym_idx][6]]
  strtab = obj[str_sh[4]:str_sh[4] + str_sh[5]]
  syms = []
  for off in range(sym_sh[4], sym_sh[4] + sym_sh[5], 16):
    st_name, st_val, st_size, st_info, st_other, st_shndx = struct.unpack_from("<IIIBBH", obj, off)
    nm = strtab[st_name:strtab.index(0, st_name)].decode()
    syms.append((nm, st_val, st_size, st_info >> 4, st_info & 0xf, st_other, st_shndx))

  # Collect allocatable input sections split into RX (code/rodata) and RW (data/bss)
  rx_secs, rw_data_secs, rw_bss_secs = [], [], []
  for i, s in enumerate(shs):
    if not (s[2] & SHF_ALLOC) or s[5] == 0: continue
    nm = sname(i)
    if nm.startswith((".note", ".comment")): continue
    if s[1] == SHT_NOBITS: rw_bss_secs.append(i)
    elif s[2] & SHF_WRITE: rw_data_secs.append(i)
    else: rx_secs.append(i)

  # Collect COMMON symbols into bss
  common_syms = [(idx, s) for idx, s in enumerate(syms) if s[6] == SHN_COMMON]

  # Parse all relocations targeting kept sections
  kept = set(rx_secs + rw_data_secs)
  relas: list[tuple[int, int, int, int]] = []  # (target_sec, r_offset, sym_idx, r_type, r_addend)
  for i, s in enumerate(shs):
    if s[1] != SHT_RELA or s[7] not in kept: continue
    for off in range(s[4], s[4] + s[5], 12):
      r_off, r_info, r_add = struct.unpack_from("<IIi", obj, off)
      relas.append((s[7], r_off, r_info >> 8, r_info & 0xff, r_add))

  # Discover external PLT and GOT symbols
  plt_syms: list[int] = []
  got_syms: list[int] = []
  def _is_ext(si:int) -> bool:
    nm, _, _, bind, _, _, shndx = syms[si]
    return shndx == SHN_UNDEF and nm != "" and nm != "_GLOBAL_OFFSET_TABLE_"

  for _, _, si, rt, _ in relas:
    if not _is_ext(si): continue
    if rt in (R_HEX_B22_PCREL, R_HEX_PLT_B22_PCREL, R_HEX_B22_PCREL_X):
      if si not in plt_syms: plt_syms.append(si)
    elif rt in (R_HEX_GOT_32_6_X, R_HEX_GOT_16_X, R_HEX_GOT_11_X):
      if si not in got_syms: got_syms.append(si)
    elif rt == R_HEX_32:
      pass  # handled in .rela.dyn
    else:
      if si not in got_syms: got_syms.append(si)

  # Build dynamic symbol table: [NULL] + defined GLOBAL/WEAK + external (PLT/GOT/RELA)
  ext_set = set(plt_syms + got_syms)
  for _, _, si, rt, _ in relas:
    if _is_ext(si): ext_set.add(si)
  def_exports = [i for i, s in enumerate(syms) if i > 0 and s[3] in (STB_GLOBAL, STB_WEAK) and s[6] not in (SHN_UNDEF,) and s[5] == 0]
  dyn_order = def_exports + sorted(ext_set - set(def_exports))
  sym_to_dyn = {si: idx + 1 for idx, si in enumerate(dyn_order)}

  dynstr = bytearray(b"\x00")
  dyn_names_bytes = [b""]
  dyn_name_offs = [0]
  for si in dyn_order:
    bname = syms[si][0].encode()
    dyn_names_bytes.append(bname)
    dyn_name_offs.append(len(dynstr))
    dynstr += bname + b"\x00"
  hash_bytes = _build_sysv_hash(dyn_names_bytes)

  # Count dynamic relocations in .rela.dyn (GOT GLOB_DAT + R_HEX_RELATIVE / R_HEX_32 from data relocs)
  data_relas = [(sec, r_off, si, rt, r_add) for sec, r_off, si, rt, r_add in relas if rt == R_HEX_32]
  n_rela_dyn = len(got_syms) + len(data_relas)
  n_rela_plt = len(plt_syms)

  # Layout RX segment starting at VA = 0x0 (file offset = 0x10000, matching ld.lld + dsp.ld)
  sec_va: dict[int, int] = {}
  rx = bytearray()
  # 1. Code sections (.text*) first, then rodata
  rx_ordered = [i for i in rx_secs if shs[i][2] & SHF_EXECINSTR] + [i for i in rx_secs if not (shs[i][2] & SHF_EXECINSTR)]
  for i in rx_ordered:
    al = max(shs[i][8], 1)
    if len(rx) % al: rx += bytes(al - len(rx) % al)
    sec_va[i] = len(rx)
    rx += obj[shs[i][4]:shs[i][4] + shs[i][5]]

  # 2. .plt (8 words PLT0 + 4 words per entry) if any external calls
  if len(rx) % 16: rx += bytes(16 - len(rx) % 16)
  plt_va = len(rx)
  plt_size = (32 + 16 * len(plt_syms)) if plt_syms else 0
  rx += bytes(plt_size)
  plt_sym_va = {si: plt_va + 32 + 16 * idx for idx, si in enumerate(plt_syms)}

  # 3. .hash, .dynsym, .dynstr, .rela.dyn, .rela.plt (all inside RX segment)
  if len(rx) % 4: rx += bytes(4 - len(rx) % 4)
  hash_va = len(rx); rx += hash_bytes
  if len(rx) % 4: rx += bytes(4 - len(rx) % 4)
  dynsym_va = len(rx); dynsym_size = (1 + len(dyn_order)) * 16; rx += bytes(dynsym_size)
  dynstr_va = len(rx); rx += dynstr
  if len(rx) % 4: rx += bytes(4 - len(rx) % 4)
  rela_dyn_va = len(rx); rela_dyn_size = n_rela_dyn * 12; rx += bytes(rela_dyn_size)
  rela_plt_va = len(rx); rela_plt_size = n_rela_plt * 12; rx += bytes(rela_plt_size)
  rx_size = len(rx)

  # Layout RW segment aligned to 4096 bytes after RX
  rw_base = round_up(rx_size, 4096)
  rw = bytearray()

  # .dynamic (up to 16 entries * 8 bytes = 128 bytes)
  dyn_va = rw_base
  dyn_entries_cap = 16
  rw += bytes(dyn_entries_cap * 8)

  # .got + .got.plt (16-byte aligned; _GLOBAL_OFFSET_TABLE_ points to .got.plt)
  if len(rw) % 16: rw += bytes(16 - len(rw) % 16)
  got_va = rw_base + len(rw)
  got_sym_va = {si: got_va + 4 * idx for idx, si in enumerate(got_syms)}
  rw += bytes(4 * len(got_syms))
  if len(rw) % 16: rw += bytes(16 - len(rw) % 16)
  gotplt_va = rw_base + len(rw)
  rw += bytes(16 + 4 * len(plt_syms))  # 4 reserved header words + 1 slot per PLT entry
  plt_got_va = {si: gotplt_va + 16 + 4 * idx for idx, si in enumerate(plt_syms)}

  # .data sections
  for i in rw_data_secs:
    al = max(shs[i][8], 1)
    if (rw_base + len(rw)) % al: rw += bytes(al - (rw_base + len(rw)) % al)
    sec_va[i] = rw_base + len(rw)
    rw += obj[shs[i][4]:shs[i][4] + shs[i][5]]
  rw_filesz = len(rw)

  # .bss sections + COMMON symbols (memsz only)
  bss_cur = rw_base + rw_filesz
  for i in rw_bss_secs:
    al = max(shs[i][8], 1)
    bss_cur = round_up(bss_cur, al)
    sec_va[i] = bss_cur
    bss_cur += shs[i][5]
  common_va: dict[int, int] = {}
  for si, s in common_syms:
    al = max(s[1], 1)
    bss_cur = round_up(bss_cur, al)
    common_va[si] = bss_cur
    bss_cur += s[2]
  rw_memsz = bss_cur - rw_base

  # Symbol VA resolver
  def sym_va(si:int) -> int:
    nm, val, _, _, _, _, shndx = syms[si]
    if nm == "_GLOBAL_OFFSET_TABLE_": return gotplt_va
    if shndx == SHN_ABS: return val
    if shndx == SHN_COMMON: return common_va[si]
    if shndx == SHN_UNDEF: return 0
    return sec_va[shndx] + val

  # Fill .plt code (matching ld.lld Hexagon PIC PLT)
  if plt_syms:
    d0 = (gotplt_va - plt_va) & 0xffffffff
    plt0 = [
      0x00004000 | _apply_mask(0x0fff3fff, d0 >> 6),
      0x6a49c01c | _apply_mask(0x00001f80, d0 & 0x3f),  # r28 = add(pc, ##gotplt - plt0)
      0xe29c420e,  # r14 -= add(r28, #16)
      0x919c404f,  # r15 = memw(r28 + #8)
      0x919cc03c,  # r28 = memw(r28 + #4)
      0x8c0e420e,  # r14 = asr(r14, #2)
      0x529cc000,  # jumpr r28
      0x5400db0c,  # trap0(#0xdb)
    ]
    struct.pack_into("<8I", rx, plt_va, *plt0)
    for idx, si in enumerate(plt_syms):
      eva = plt_va + 32 + 16 * idx
      d = (plt_got_va[si] - eva) & 0xffffffff
      ent = [
        0x00004000 | _apply_mask(0x0fff3fff, d >> 6),
        0x6a49c00e | _apply_mask(0x00001f80, d & 0x3f),  # r14 = add(pc, ##slot - eva)
        0x918ec01c,  # r28 = memw(r14 + #0)
        0x529cc000,  # jumpr r28
      ]
      struct.pack_into("<4I", rx, eva, *ent)

  # Fill .dynsym
  for idx, si in enumerate(dyn_order):
    nm, val, sz, bind, typ, other, shndx = syms[si]
    out_shndx = 0 if shndx == SHN_UNDEF else 1
    out_val = 0 if shndx == SHN_UNDEF else sym_va(si)
    struct.pack_into("<IIIBBH", rx, dynsym_va + (idx + 1) * 16, dyn_name_offs[idx + 1], out_val, sz, (bind << 4) | typ, other, out_shndx)

  # Apply relocations and collect .rela.dyn / .rela.plt
  rela_dyn_entries: list[tuple[int, int, int]] = [(got_sym_va[si], (sym_to_dyn[si] << 8) | R_HEX_GLOB_DAT, 0) for si in got_syms]
  rela_plt_entries: list[tuple[int, int, int]] = [(plt_got_va[si], (sym_to_dyn[si] << 8) | R_HEX_JMP_SLOT, 0) for si in plt_syms]

  def read_u32(va:int) -> int:
    return struct.unpack_from("<I", rx, va)[0] if va < rw_base else struct.unpack_from("<I", rw, va - rw_base)[0]
  def write_u32(va:int, v:int):
    if va < rw_base: struct.pack_into("<I", rx, va, v & 0xffffffff)
    else: struct.pack_into("<I", rw, va - rw_base, v & 0xffffffff)

  for sec, r_off, si, rt, r_add in relas:
    P = sec_va[sec] + r_off
    S = plt_sym_va[si] if (_is_ext(si) and si in plt_sym_va and rt in (R_HEX_B22_PCREL, R_HEX_PLT_B22_PCREL, R_HEX_B22_PCREL_X)) else sym_va(si)
    insn = read_u32(P)
    if rt == R_HEX_32:
      if _is_ext(si):
        write_u32(P, 0)
        rela_dyn_entries.append((P, (sym_to_dyn[si] << 8) | R_HEX_32, r_add))
      else:
        write_u32(P, S + r_add)
        rela_dyn_entries.append((P, R_HEX_RELATIVE, S + r_add))
    elif rt == R_HEX_32_PCREL:
      write_u32(P, (S + r_add - P) & 0xffffffff)
    elif rt in (R_HEX_B22_PCREL, R_HEX_PLT_B22_PCREL):
      write_u32(P, insn | _apply_mask(0x01ff3ffe, ((S + r_add - P) >> 2) & 0x3fffff))
    elif rt == R_HEX_B15_PCREL:
      write_u32(P, insn | _apply_mask(0x00df20fe, ((S + r_add - P) >> 2) & 0x7fff))
    elif rt == R_HEX_B13_PCREL:
      write_u32(P, insn | _apply_mask(0x00202ffe, ((S + r_add - P) >> 2) & 0x1fff))
    elif rt == R_HEX_B9_PCREL:
      write_u32(P, insn | _apply_mask(0x003000fe, ((S + r_add - P) >> 2) & 0x1ff))
    elif rt == R_HEX_B7_PCREL:
      write_u32(P, insn | _apply_mask(0x00001f18, ((S + r_add - P) >> 2) & 0x7f))
    elif rt == R_HEX_B32_PCREL_X:
      val = (S + r_add - P) & 0xffffffff
      write_u32(P, insn | _apply_mask(0x0fff3fff, val >> 6))
    elif rt == R_HEX_6_PCREL_X:
      val = (S + r_add - P) & 0xffffffff
      write_u32(P, insn | _apply_mask(_find_mask_r6(insn), val & 0x3f))
    elif rt == R_HEX_B22_PCREL_X:
      write_u32(P, insn | _apply_mask(0x01ff3ffe, (S + r_add - P) & 0x3f))
    elif rt == R_HEX_B15_PCREL_X:
      write_u32(P, insn | _apply_mask(0x00df20fe, (S + r_add - P) & 0x3f))
    elif rt == R_HEX_B13_PCREL_X:
      write_u32(P, insn | _apply_mask(0x00202ffe, (S + r_add - P) & 0x3f))
    elif rt == R_HEX_B9_PCREL_X:
      write_u32(P, insn | _apply_mask(0x003000fe, (S + r_add - P) & 0x3f))
    elif rt == R_HEX_B7_PCREL_X:
      write_u32(P, insn | _apply_mask(0x00001f18, (S + r_add - P) & 0x3f))
    elif rt == R_HEX_GOT_32_6_X:
      val = (got_sym_va[si] - gotplt_va) & 0xffffffff
      write_u32(P, insn | _apply_mask(0x0fff3fff, val >> 6))
    elif rt == R_HEX_GOT_11_X:
      val = (got_sym_va[si] - gotplt_va) & 0xffffffff
      write_u32(P, insn | _apply_mask(_find_mask_r11(insn), val & 0x3f))
    elif rt == R_HEX_GOT_16_X:
      val = (got_sym_va[si] - gotplt_va) & 0xffffffff
      write_u32(P, insn | _apply_mask(_find_mask_r16(insn), val & 0x3f))
    elif rt == R_HEX_GOTREL_32_6_X:
      val = (S + r_add - gotplt_va) & 0xffffffff
      write_u32(P, insn | _apply_mask(0x0fff3fff, val >> 6))
    elif rt == R_HEX_GOTREL_11_X:
      val = (S + r_add - gotplt_va) & 0xffffffff
      write_u32(P, insn | _apply_mask(_find_mask_r11(insn), val & 0x3f))
    elif rt == R_HEX_GOTREL_16_X:
      val = (S + r_add - gotplt_va) & 0xffffffff
      write_u32(P, insn | _apply_mask(_find_mask_r16(insn), val & 0x3f))
    elif rt == R_HEX_32_6_X:
      write_u32(P, insn | _apply_mask(0x0fff3fff, ((S + r_add) & 0xffffffff) >> 6))
    elif rt == R_HEX_6_X:
      write_u32(P, insn | _apply_mask(_find_mask_r6(insn), (S + r_add) & 0x3f))
    elif rt == R_HEX_11_X:
      write_u32(P, insn | _apply_mask(_find_mask_r11(insn), (S + r_add) & 0x3f))
    elif rt == R_HEX_16_X:
      write_u32(P, insn | _apply_mask(_find_mask_r16(insn), (S + r_add) & 0x3f))
    else:
      raise RuntimeError(f"unsupported Hexagon relocation type {rt} for symbol {syms[si][0]!r}")

  for idx, (off, info, add) in enumerate(rela_dyn_entries):
    struct.pack_into("<IIi", rx, rela_dyn_va + idx * 12, off, info, add)
  for idx, (off, info, add) in enumerate(rela_plt_entries):
    struct.pack_into("<IIi", rx, rela_plt_va + idx * 12, off, info, add)

  # Fill .dynamic
  dyn_ents: list[tuple[int, int]] = [
    (DT_HASH, hash_va), (DT_SYMTAB, dynsym_va), (DT_SYMENT, 16), (DT_STRTAB, dynstr_va), (DT_STRSZ, len(dynstr)),
  ]
  if rela_dyn_entries: dyn_ents += [(DT_RELA, rela_dyn_va), (DT_RELASZ, len(rela_dyn_entries) * 12), (DT_RELAENT, 12)]
  if rela_plt_entries: dyn_ents += [(DT_JMPREL, rela_plt_va), (DT_PLTRELSZ, len(rela_plt_entries) * 12), (DT_PLTREL, 7), (DT_PLTGOT, gotplt_va)]
  dyn_ents.append((DT_NULL, 0))
  dyn_size = len(dyn_ents) * 8
  for idx, (tag, val) in enumerate(dyn_ents): struct.pack_into("<II", rw, idx * 8, tag, val)

  # Assemble ELF32 file with 0x10000 file offset for RX segment (matches p_align=0x10000)
  rx_off = 0x10000
  rw_off = rx_off + rw_base
  ehdr = struct.pack("<16sHHIIIIIHHHHHH",
    b"\x7fELF\x01\x01\x01" + bytes(9), ET_DYN, EM_HEXAGON, 1, 0, 52, 0, e_flags_in, 52, 32, 3, 40, 0, 0)
  ph0 = struct.pack("<8I", PT_LOAD, rx_off, 0, 0, rx_size, rx_size, PF_R | PF_X, 0x10000)
  ph1 = struct.pack("<8I", PT_LOAD, rw_off, rw_base, rw_base, rw_filesz, rw_memsz, PF_R | PF_W, 0x10000)
  ph2 = struct.pack("<8I", PT_DYNAMIC, rw_off, dyn_va, dyn_va, dyn_size, dyn_size, PF_R | PF_W, 4)

  out = bytearray(rw_off + rw_filesz)
  out[:52] = ehdr
  out[52:84] = ph0
  out[84:116] = ph1
  out[116:148] = ph2
  out[rx_off:rx_off + rx_size] = rx
  out[rw_off:rw_off + rw_filesz] = rw
  return bytes(out)
