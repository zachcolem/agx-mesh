# Included from src/asahi/meson.build in the disposable Mesa checkout.
executable(
  'agx-spirv', 'compile.c',
  build_by_default : false,
  link_with : [libasahi_compiler, libagx2_disasm, libagx3b_disasm, libasahi_lib, libasahi_layout],
  include_directories : [inc_include, inc_src, inc_asahi, include_directories('../libagx')],
  c_args : [pre_args, no_override_init_args],
  dependencies : [idep_nir, idep_mesautil, idep_vtn, idep_agx_pack],
)

executable(
  'agx-spirv-g14x', 'compile.c',
  build_by_default : false,
  link_with : [libasahi_compiler, libagx2_disasm, libagx3b_disasm, libasahi_lib, libasahi_layout],
  include_directories : [inc_include, inc_src, inc_asahi, include_directories('../libagx')],
  c_args : ['-DBA_G14X', pre_args, no_override_init_args],
  dependencies : [idep_nir, idep_mesautil, idep_vtn, idep_agx_pack],
)

executable(
  'agx-spirv-m4', 'compile.c',
  build_by_default : false,
  link_with : [libasahi_compiler, libagx2_disasm, libagx3b_disasm, libasahi_lib, libasahi_layout],
  include_directories : [inc_include, inc_src, inc_asahi, include_directories('../libagx')],
  c_args : ['-DBA_G16', pre_args, no_override_init_args],
  dependencies : [idep_nir, idep_mesautil, idep_vtn, idep_agx_pack],
)
