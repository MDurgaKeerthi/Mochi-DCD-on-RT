# All rights reserved by the authors

add_compile_definitions(NUM_PARTICLES=${NUM_PARTICLES})
add_compile_definitions(BOX_WIDTH=${BOX_WIDTH})
add_compile_definitions(RENDER=${RENDER})
add_compile_definitions(COUNT_COLLISIONS=${COUNT_COLLISIONS})

embed_ptx(
  OUTPUT_TARGET
    sample23-3Dparticlesim-ptx
  PTX_LINK_LIBRARIES
    owl::owl
  SOURCES
    deviceCode.cu
)

add_executable(sample23-3Dparticlesim hostCode.cu)

target_link_libraries(sample23-3Dparticlesim
  PRIVATE
    sample23-3Dparticlesim-ptx
    owl::owl
    stb_image
)
