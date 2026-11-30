# Forge status

Generated 2026-11-30 06:51 UTC. Base: `main` at `136703a357`. Branch `forge/main` at `136703a357`: **0 of 0 open pull requests** merged, building (`cargo check --workspace --all-targets`) and passing the asset policy. Rules: [docs/forge.md](https://github.com/KevinPratap/ApexVI/blob/main/docs/forge.md).

| Result | Pull requests |
|---|---:|

## Tests on the branch

`cargo test --workspace --no-fail-fast`: **713 passed, 5 failed, 12 ignored** (where the Forge ran; GPU tests skip without a GPU). Failing tests do not keep a pull request out; they are listed for the authors.

- `emit::intersect_tests::the_32_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card`
- `emit::intersect_tests::the_32_bit_node_test_over_title_memory_matches_the_reference_on_the_card`
- `emit::intersect_tests::the_64_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card`
- `emit::intersect_tests::the_64_bit_node_test_over_title_memory_matches_the_reference_on_the_card`
- `watch::tests::written_pages_are_reported_to_every_asker`
