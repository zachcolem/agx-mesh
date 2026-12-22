# SPDX-License-Identifier: MIT
# Included from the end of src/asahi/meson.build in a disposable Mesa tree.
executable(
  'agx-native-gen', 'generate.c',
  link_with : [libasahi_compiler, libagx2_disasm, libagx3b_disasm, libasahi_lib, libasahi_layout],
  include_directories : [inc_include, inc_src, inc_asahi, include_directories('../libagx')],
  c_args : [pre_args, no_override_init_args],
  dependencies : [idep_nir, idep_mesautil, idep_vtn, idep_agx_pack],
)
