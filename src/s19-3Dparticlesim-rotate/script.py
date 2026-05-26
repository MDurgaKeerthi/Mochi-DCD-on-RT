import os

n = 100000
render = 1
frames = 200
dataset = "../../datasets/100k_particles.txt"

cmake_cmd = "cmake -B ../../build/ -S ../../  -DBOX_WIDTH=1.0 -DRENDER=" + str(render) + " -DCOUNT_COLLISIONS=0 -DNUM_PARTICLES=" + str(n) 
make_cmd = "make -C ../../build sample19-3Dparticlesim-rotate -s"
run_cmd = "../../build/sample19-3Dparticlesim-rotate " + dataset + " " + str(frames) 

os.system(cmake_cmd)
os.system(make_cmd)
os.system(run_cmd)
