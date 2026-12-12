# Third-Party Licenses & Provenance Policy (`llama.cpp-emeans` RDNA2 v2)

**Hard Policy:** Only **MIT** and **Apache-2.0** licensed code may be ported, vendored, or adapted into this repository. Any repository with `NOASSERTION`, `NONE`, GPL/LGPL, or unclear licensing is strictly **concept-only** (zero copied code, clean-room reimplementation only).

## Permitted Upstream & Third-Party Sources (MIT / Apache-2.0)

| Project / Component | License | Upstream URL / Reference | Status in Repo |
|---|---|---|---|
| `ggml-org/llama.cpp` | MIT | https://github.com/ggml-org/llama.cpp | Base engine (`230c2d5d6`, Phase 1 rebase target `b7eeced21`) |
| `llama.cpp` PR `#30966` (`--moe-cache-mib`) | MIT | `ggml-org/llama.cpp#30966` | Merged upstream |
| `llama.cpp` PR `#31669` (`rs_replay`) | MIT | `ggml-org/llama.cpp#31669` | Merged upstream |
| `llama.cpp` PR `#27342` (`draft-dflash`) | MIT | `ggml-org/llama.cpp#27342` | Merged upstream |
| `llama.cpp` PR `#33626` (Qwen4 support) | MIT | `ggml-org/llama.cpp#33626` | Merged upstream |
| `navi21-optimizations` (selected RDNA2 patches `0001-0008, 0012, 0014`) | MIT | Planned Phase 1 port (scaled for `gfx1031` 40 CUs) | Not yet ported (Phase 1) |
| `hybrid-suffix-speculative-decoding` (Dual-SA C++ suffix matcher) | MIT | Planned Phase 1 port | Not yet ported (Phase 1) |
| `freriadoc/Avalon` | MIT | https://github.com/freriadoc/Avalon | External Phase 0 benchmark baseline only (not vendored) |

## Explicitly Excluded / Concept-Only Sources (Zero Code Copied)

- `seppia` (`NOASSERTION` / `NONE`) — concept-only, zero copied code.
- `moe-autopilot` (`NOASSERTION` / `NONE`) — concept-only, zero copied code.
- `memoriaru` (`NOASSERTION` / `NONE`) — concept-only, zero copied code.
- `9070XT-EXL3` (`NOASSERTION` / `NONE`) — concept-only, zero copied code.
- `stew675/llama-cpp-rdna-boosts` — RDNA3/4 WMMA-only; not applicable to `gfx1031` (RDNA2 has no WMMA). Clean-room MIT WY-form GDN `C=32` planned for Phase 1.

## License Texts

- MIT License: See root `LICENSE` in this repository.
- Apache-2.0 License: https://www.apache.org/licenses/LICENSE-2.0
