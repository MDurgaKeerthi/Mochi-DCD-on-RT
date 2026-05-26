# Mochi
### Collision detection using GPU RT architecture

![Rotating Particles](img/particles.gif "Rotating Particles")

#### Compiling and Running:
Install prerequisites:
- CMake
- Cuda 12.2
- OptiX 8
- Python >= 3.10
- Dependencies for [OWL](owl_README.md)

Build and Run Mochi:
- Move into either sample directory
```
cd src/s23-3dparticlesim
```
- Run the python script that will build and run the code
```
python script.py
```
- (Optional) Change parameters in the python script
    - `n`: Number of particles to simulate
    - `render`: Set this to `1` to render images of the simulation. Ensure you have an `output` folder in the sample directory.
    - `frames`: The number of timesteps to run for (frames to simulate)
    - `dataset`: The file to read particle data from


#### Directory Structure:
- 3rdParty: External libraries used for saving images.
- datasets: Sample particle files to run on. Included is one file containing 100,000 particles. 
- owl: The [Optix Wrapper Library](https://github.com/owl-project/owl).
- src: Mochi source code. s19 renders particles under rotating gravity effects. s23 renders particles under freefall.
- taichi: Collision detection scripts using [Taichi](https://www.taichi-lang.org/), a high-performance computing framework for python. Used as a baseline comparison for Mochi.