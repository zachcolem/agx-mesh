# Included from src/asahi/meson.build in the disposable Mesa checkout.
foreach name, flags : {
  'agx-spirv'      : [],
  'agx-spirv-g14x' : ['-DBA_G14X'],
  'agx-spirv-g15s' : ['-DBA_G15S'],
  'agx-spirv-m4'   : ['-DBA_G16'],
}
  executable(
    name, 'compile.c',
    build_by_default : false,
    link_with : [libasahi_compiler, libagx2_disasm, libagx3b_disasm, libasahi_lib, libasahi_layout],
    include_directories : [inc_include, inc_src, inc_asahi, include_directories('../libagx')],
    c_args : flags + [pre_args, no_override_init_args],
    dependencies : [idep_nir, idep_mesautil, idep_vtn, idep_agx_pack],
  )
endforeach
