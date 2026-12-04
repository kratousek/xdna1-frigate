// SPDX-License-Identifier: Apache-2.0
// [xopt] Stand-alone bootgen built from the static library iree-compile links (same code that builds the PDIs).
extern int iree_aie_bootgen_main(int argc, const char *argv[]);
int main(int argc, const char **argv) { return iree_aie_bootgen_main(argc, argv); }
