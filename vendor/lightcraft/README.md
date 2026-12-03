The RAF decoder of LightCraft (https://github.com/storytold/lightcraft), tag v0.21.1, commit 361e3bc,
MIT OR Apache-2.0 (LICENSE-MIT, LICENSE-APACHE here).

Copied with `git archive`: the crate `lightcraft-raw` and the four workspace crates it depends on, and the workspace
`Cargo.toml` they inherit versions from. Changed against the original: `members` in `Cargo.toml` narrowed to
`crates/*`; tests, examples and `[dev-dependencies]` removed (they need crates that are not copied). No source file
is edited. The crates `craft-tiff` and `craft-crw` are still fetched by cargo from github.com/storytold/craft-libs.
