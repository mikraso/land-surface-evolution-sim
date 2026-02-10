"""

The purpose of this script is to emulate the erosion methods outlined in:

https://www.youtube.com/watch?v=eaXk97ujbPQ
https://www.firespark.de/resources/downloads/implementation%20of%20a%20methode%20for%20hydraulic%20erosion.pdf

"""

# IMPORTS

import math
import matplotlib
matplotlib.use('TKAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
import random
import rasterio
import scipy as sp
import scipy.ndimage
import time
start_time = time.time()

from modules.droplet import droplet

# OTHER IMPORTS

with rasterio.open('./inputs/WillCo_DEM.tif') as elev_rast:
    elev_array = elev_rast.read(1)
    elev_affine = elev_rast.profile["transform"]

# DIRECTORY OPERATIONS
outputs_fp = './outputs'
if not os.path.isdir(outputs_fp):
    os.mkdir(outputs_fp)

# PRE-LOOP

# plt.rcParams['animation.ffmpeg_path'] = os.path.join('venv', 'Lib', 'site-packages',
#                                                      'imageio_ffmpeg', 'binaries', 'ffmpeg-win64-v4.2.2.exe')

FFMpegWriter = animation.writers['ffmpeg']
writer = FFMpegWriter(fps=5)

### PRE-LOOP

# ESTABLISH FIGURE
fig, ax = plt.subplots(1,1, figsize=(12,12), subplot_kw=dict(projection='3d'))

space_dim = 40
space_dim_x = space_dim*1
space_dim_y = space_dim*1
tile_res = 10
nnodes = (space_dim // tile_res) * tile_res
x = np.arange(0, nnodes, 1)
y = np.arange(0, nnodes, 1)
x2 = np.append(0, x.flatten())
y2 = np.append(0, y.flatten())
x2, y2 = np.meshgrid(x2, y2)
z = np.zeros(x2.shape)
tiles = np.random.randint(5, 9, size=(tile_res, tile_res)) / 10

# nodes per tile
npt = space_dim // tile_res
for rrr in range(tiles.shape[0]):
    for ccc in range(tiles.shape[1]):
        z[rrr * npt:((rrr + 1) * npt) + 1,
        ccc * npt:((ccc + 1) * npt) + 1] = tiles[rrr, ccc]

# Apply gaussian filter
sigma = [1, 1]  # sigma_x, sigma_y
z = sp.ndimage.filters.gaussian_filter(z, sigma, mode='nearest')

# new method, ingore all work preceding gaussian filter, now use DEM "normalized"
z = (elev_array - (np.min(elev_array) * 0.25)) / (np.max(elev_array - (np.min(elev_array) * 0.25)) * 1.25)

dimension = np.min(z.shape)

row, col = np.meshgrid(np.arange(0, dimension,2), np.arange(0, dimension,2),)
z = z[row, col]

nnodes = z.shape[0]*z.shape[1]
x = np.arange(0, z.shape[1], 1)
y = np.arange(0, z.shape[0], 1)
# x2 = np.append(0, x.flatten())
# y2 = np.append(0, y.flatten())
x2, y2 = np.meshgrid(x, y)
space_dim_x = z.shape[1]
space_dim_y = z.shape[0]

z_og = z.copy()

# wrap z with value
z_wrap = np.zeros((z.shape[0] + 2, z.shape[1] + 2)) + np.min(z)
z_wrap[1:-1, 1:-1] = z
z_wrap[0,0] = 1

clim_set = np.zeros((z_wrap.shape[0] + 2, z_wrap.shape[1] + 2))
clim_set[0,0] = 1
clim_set[0,1] = 1
clim_set[1,0] = 1

clim_nnodes= clim_set.shape[0]*clim_set.shape[1]
clim_x = np.arange(0, clim_set.shape[1], 1)
clim_y = np.arange(0, clim_set.shape[0], 1)
# x2 = np.append(0, x.flatten())
# y2 = np.append(0, y.flatten())
clim_x2, clim_y2 = np.meshgrid(clim_x, clim_y)
clim_space_dim_x = clim_set.shape[1]
clim_space_dim_y = clim_set.shape[0]

# impervious to erosion
impervious = np.zeros(z_wrap.shape)

impervious = impervious - 999.99
impervious[z_wrap.shape[0]//4:3*z_wrap.shape[0]//4, z_wrap.shape[1]//4:3*z_wrap.shape[1]//4] = 0.60

# impart impervious on z_wrap

z_wrap = np.where(z_wrap < impervious, impervious, z_wrap)

# %% MAIN LOOP
slope = np.zeros(z.shape)
flacc = np.zeros(z.shape)
max_slope = 0
stored_max = 0

# MAIN LOOP
# prep coordinates to loop over, recall row-col and x-y are flipped
coord_list_full = []
for iii in zip(y2.flatten(), x2.flatten()):
    coord_list_full.append(iii)

print('len(coord_list_full):', len(coord_list_full))

droplet_list = []
counter = 0
with writer.saving(fig, './outputs/movie_WillCo_clim_test.mp4', 200):
    for eon in range(20):

        # shuffle in place
        random.shuffle(coord_list_full)

        # truncate
        coord_list = coord_list_full[0:len(coord_list_full) // 10]

        for iii, r_c in enumerate(coord_list):

            # figure things
            ax.clear()

            # create droplet and add to list
            droplet_list.append(droplet((r_c[0] - 1, r_c[1] - 1)))

            # run through existing droplets, trip kick code if droplet shouldn't continue
            kick_code = [0] * len(droplet_list)
            for iii2, drp in enumerate(droplet_list):

                # rainfall erodes when it lands, too!
                drp.splash_erosion(z_wrap, impervious=impervious)

                # determine movement direction and slope
                drp.grad_dir_move(z_wrap)

                # determine sediment capacity
                drp.sediment_capacity()

                # determine inertia to control direction
                drp.inertia_calc()

                # given gradient direction, sediment capacity, inertia, erode and deposit material
                z_wrap = drp.erode_deposit(z_wrap, impervious=impervious)

                # evaporate part of the droplet to give it a finite lifespan
                z_wrap = drp.evaporation(z_wrap)

                # if droplet runs out of water, goodbye!
                if drp.water_new <= drp.p_evaporation:
                    kick_code[iii2] = 1

                # if droplet approaches the edge of raster, goodbye! (but ths does mean the perimeter goes untouched
                if drp.row_new <= 1 or drp.col_new <= 1 or drp.row_new >= z.shape[0] - 1 or drp.col_new >= z.shape[1] - 1:
                    kick_code[iii2] = 1

                    # one last chance to do something before exiting
                    z_wrap = drp.erode_deposit(z_wrap, impervious=impervious)

                    # could choose to deposit here?

                # plot points
                # ax.scatter(drp.rc_log[0], drp.rc_log[1], z_wrap[drp.rc_log[0], drp.rc_log[1]] + 10,
                #            s=20, c=drp.color, depthshade=False, alpha = 1)

            # use kick code to build new list and copy over old
            new_drp_list = []
            for idx, iii3 in enumerate(kick_code):
                if iii3 == 0:
                    new_drp_list.append(droplet_list[idx])

            droplet_list = new_drp_list.copy()

            # print how many droplets currently in sim
            counter += 1
            print('eon ' + str(eon) + ':',
                  str(len(droplet_list)), 'drops in sim,',
                  str(counter), 'drops total')

            # take only center of z_wrap and rewrite to z
            z = z_wrap[1:-1, 1:-1]
            clim_set[1:-1, 1:-1] = z_wrap

        # # azimuthal and lateral view angles (degrees)
        # ax.view_init(30, 0)  # counter/10
        # ax.set_xlim3d(0, space_dim_x)
        # ax.set_ylim3d(0, space_dim_y)
        # ax.set_zlim3d(0, 1)
        #
        # ax.plot_trisurf(y2.flatten(), x2.flatten(), z.flatten(),
        #                 linewidth=0.2,
        #                 antialiased=True,
        #                 cmap='terrain')

        # azimuthal and lateral view angles (degrees)
        ax.view_init(45, 0)  # counter/10
        ax.set_xlim3d(3, clim_space_dim_x-4)
        ax.set_ylim3d(3, clim_space_dim_y-4)
        ax.set_zlim3d(0, 1)

        ax.plot_trisurf(clim_y2.flatten(), clim_x2.flatten(), clim_set.flatten(),
                        linewidth=0.2,
                        antialiased=True,
                        cmap='terrain')

        # if eon % 5 == 0:
        writer.grab_frame()
            # plt.show()
            # print(z[droplet_list[0].rc_log[0], droplet_list[0].rc_log[1]])

print("\nRunning the WHOLE script took {0:0.2f} minutes\n"
  .format((time.time() - start_time)/60))

