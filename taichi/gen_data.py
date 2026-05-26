# This code is adopted from https://github.com/taichi-dev/taichi_dem

# python gen_data.py file_name_to_write dimension
import taichi as ti
import math
import os
import sys
import numpy

ti.init(arch=ti.gpu)
vec = ti.math.vec2

dim = int(sys.argv[2]) 
if dim == 2:
    vec = ti.math.vec2
elif dim == 3:
    vec = ti.math.vec3
else:
    print("unsupported dimension\n")

#3d dataset config
# n = 5000000 # Number of grains
# box_width = 1.0
# grain_r_min = 0.0005
# grain_r_max = 0.0006
# density = 500.0
# grid_size = 512

#3d dataset diff radius config
n = 1000000 # Number of grains
box_width = 16
grain_r_min = 0.0005
grain_r_max = 0.06 #0.06,0.006,0.0006
density = 500.0
grid_size = 128

#2d dataset config
# n = 1000000 # Number of grains
# box_width = 4.0
# grain_r_min = 0.0005
# grain_r_max = 0.0006
# density = 500.0
# grid_size = 2048

grid_cell_size = box_width / grid_size  
print(f"Grid size: {grid_size}x{grid_size}")
print(grid_cell_size, grain_r_max * 2)
assert grain_r_max * 2 < grid_cell_size

@ti.dataclass
class Grain:
    p: vec  # Position
    m: ti.f32  # Mass
    r: ti.f32  # Radius
    v: vec  # Velocity

gf = Grain.field(shape=(n, ))


@ti.kernel
def init():
    for i in gf:
        # Spread grains in a restricted area.
        l = i * grid_cell_size
        padding = 1.0
        region_width = box_width - padding * 2
        pos = vec(l % region_width + padding + grid_cell_size * ti.random() * 0.2, 
                    l // region_width * grid_cell_size + 1.0)
        gf[i].p = pos
        gf[i].r = ti.random() * (grain_r_max - grain_r_min) + grain_r_min
        gf[i].m = density * math.pi * gf[i].r**2

#0.006 padding-0.15, x-random 0.002, y_height 0.3     
#0.006 padding-0.15, x-random 0.0002, y_height 0.3     

@ti.kernel
def init_3d():

    padding = 0
    region_width = box_width - padding * 2
    n_perline = region_width/grid_cell_size

    for i in gf:
        # Spread grains in a restricted area.
        l = i * grid_cell_size

        pos = vec((i % n_perline)*grid_cell_size + padding ,
                i / (n_perline * n_perline) * grid_cell_size ,
                (i/n_perline)%n_perline * grid_cell_size )
        gf[i].p = pos
        gf[i].r = ti.random() * (grain_r_max - grain_r_min) + grain_r_min
        gf[i].m = density * math.pi * gf[i].r**2


@ti.kernel
def init_2d_velocity():
    vel_magnitude = 10.0
    for i in gf:
        # Spread grains in a restricted area.
        l = i * grid_cell_size
        padding = 0.1
        region_width = box_width - padding * 2
        pos = vec(l % region_width + padding + grid_cell_size * ti.random() * 0.2, 
                    l // region_width * grid_cell_size + 0.4)
        gf[i].p = pos
        gf[i].r = ti.random() * (grain_r_max - grain_r_min) + grain_r_min
        gf[i].m = density * math.pi * gf[i].r**2
        angle = ti.random()*2*math.pi
        gf[i].v = vec(vel_magnitude * ti.cos(angle), vel_magnitude*ti.sin(angle))


def write_2d():
    with open(sys.argv[1], 'w') as file_:
        pos = gf.p.to_numpy()
        rad = gf.r.to_numpy()
        mas = gf.m.to_numpy()

        for i in range(len(pos)):
            file_.write('%f %f %f %f %f\n' % (pos[i, 0], pos[i, 1], 0.0, rad[i], mas[i]))

        print(numpy.max(pos))

def write_3d():
    with open(sys.argv[1], 'w') as file_:
        pos = gf.p.to_numpy()
        rad = gf.r.to_numpy()
        mas = gf.m.to_numpy()

        for i in range(len(pos)):
            file_.write('%f %f %f %f %f\n' % (pos[i, 0], pos[i, 1], pos[i,2], rad[i], mas[i]))

        print(numpy.max(pos))

def write_2d_velocity():
    with open(sys.argv[1], 'w') as file_:
        pos = gf.p.to_numpy()
        rad = gf.r.to_numpy()
        mas = gf.m.to_numpy()
        vel = gf.v.to_numpy()

        for i in range(len(pos)):
            file_.write('%f %f %f %f %f %f %f\n' % (pos[i, 0], pos[i, 1], 0.0, rad[i], mas[i], vel[i,0], vel[i,1]))

        print(numpy.max(pos))


if dim == 2:
    init()
    write_2d()
    # init_2d_velocity()
    # write_2d_velocity()
elif dim == 3:
    init_3d()
    write_3d()
    
