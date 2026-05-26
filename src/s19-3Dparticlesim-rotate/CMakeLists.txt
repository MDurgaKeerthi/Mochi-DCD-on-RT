# All rights reserved by the authors

add_compile_definitions(NUM_PARTICLES=${NUM_PARTICLES})
add_compile_definitions(BOX_WIDTH=${BOX_WIDTH})
add_compile_definitions(RENDER=${RENDER})
add_compile_definitions(COUNT_COLLISIONS=${COUNT_COLLISIONS})

embed_ptx(
  OUTPUT_TARGET
    sample19-3Dparticlesim-rotate-ptx
  PTX_LINK_LIBRARIES
    owl::owl
  SOURCES
    deviceCode.cu
)

add_executable(sample19-3Dparticlesim-rotate hostCode.cu)

target_link_libraries(sample19-3Dparticlesim-rotate
  PRIVATE
    sample19-3Dparticlesim-rotate-ptx
    owl::owl
    stb_image
)
