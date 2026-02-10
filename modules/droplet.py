"""
The purpose of this script is to house the droplet class for managing the attributes and methods of a droplet in th sim

author: mikraso
"""

import math
import numpy as np

class droplet:

    def __init__(self, coords):
        self.row_old = coords[0]
        self.col_old = coords[1]
        self.row_new = coords[0]
        self.col_new = coords[1]
        self.rc_log = [[self.row_old], [self.col_old]]
        self.water_old = 1
        self.water_new = 1
        self.inertia = 0
        self.inertia_min = 0.1
        self.sed_cap = 0
        self.sed_old = 0
        self.sed_new = 0
        self.eroded = 0
        self.deposited = 0
        self.dir_old = np.array([0, 0])
        self.dir_new = np.array([0, 0])
        self.grad_old = np.array([0, 0])
        self.grad_new = np.array([0, 0])
        self.hdif_d8 = np.array([0, 0, 0, 0, 0, 0, 0, 0])
        self.hdif = 0
        self.vel_old = 0
        self.vel_new = 0
        self.p_capacity = 0.9
        self.p_deposition = 0.001
        self.p_erosion = 0.9
        self.p_evaporation = 0.00001  # 0.005
        self.p_gravity = 9.8
        self.p_inertia = 0.1
        self.p_minslope = 1e-6
        self.color = np.asarray([[np.random.randint(0, 256, dtype='int') / 255,
                                  np.random.randint(0, 256, dtype='int') / 255,
                                  np.random.randint(0, 256, dtype='int') / 255,
                                  1]])

    def grad_dir_move(self, z):
        # GRADIENT AND DIRECTION
        # [north, northeast, east, southeast, south, southwest, west, northwest]
        self.hdif_d8 = np.array(
            [z[self.row_old - 1, self.col_old    ] - z[self.row_old, self.col_old],
             z[self.row_old - 1, self.col_old + 1] - z[self.row_old, self.col_old],
             z[self.row_old,     self.col_old + 1] - z[self.row_old, self.col_old],
             z[self.row_old + 1, self.col_old + 1] - z[self.row_old, self.col_old],
             z[self.row_old + 1, self.col_old    ] - z[self.row_old, self.col_old],
             z[self.row_old + 1, self.col_old - 1] - z[self.row_old, self.col_old],
             z[self.row_old,     self.col_old - 1] - z[self.row_old, self.col_old],
             z[self.row_old - 1, self.col_old - 1] - z[self.row_old, self.col_old]]
        )

        # if land is flat
        if (self.hdif_d8 == 0).all():
            self.grad_new = np.array([0, 0])
            self.dir_new[0] = np.random.randint(-1, 2)
            self.dir_new[1] = np.random.randint(-1, 2)
        # if there are two equal minimums
        elif len(np.where(self.hdif_d8 == np.min(self.hdif_d8))[0]) != 1:
            self.grad_new = self.grad_old
            self.dir_new = self.dir_old

        # if all slopes are positive
        elif np.min(self.hdif_d8) > 0:
            self.grad_new = np.array([0, 0])
            self.dir_new = np.array([0, 0])

        # for the general case where there is a single, negative minimum hdif in hdif_d8
        else:
            if np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 0:
                self.grad_new = np.array([-1, 0])
            elif np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 1:
                self.grad_new = np.array([-1, 1])
            elif np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 2:
                self.grad_new = np.array([0, 1])
            elif np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 3:
                self.grad_new = np.array([1, 1])
            elif np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 4:
                self.grad_new = np.array([1, 0])
            elif np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 5:
                self.grad_new = np.array([1, -1])
            elif np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 6:
                self.grad_new = np.array([0, -1])
            elif np.where(self.hdif_d8 == np.min(self.hdif_d8))[0] == 7:
                self.grad_new = np.array([-1, -1])

            # print('gn', np.where(self.hdif_d8 == np.min(self.hdif_d8))[0], self.grad_new, self.dir_old)

            # if grad_new comes out [0,0], let inertia carry it forward
            self.dir_new = (self.grad_new * (1 - self.p_inertia)) - (self.dir_old * self.p_inertia)

            if np.max(np.abs(self.dir_new)) != 0:
                self.dir_new = np.round(self.dir_new / np.max(np.abs(self.dir_new)))
            else:
                self.dir_new = np.array([0, 0])

            self.dir_old = self.dir_new.copy()

        # MOVEMENT
        self.row_new = int(self.row_old + self.dir_new[0])
        self.col_new = int(self.col_old + self.dir_new[1])
        self.rc_log[0].append(self.row_new)
        self.rc_log[1].append(self.col_new)

        # HDIFF
        self.hdif = z[self.row_new, self.col_new] - z[self.row_old, self.col_old]

        # print('hdiff', self.hdif, np.min(self.hdif_d8))

        # VELOCITY
        self.vel_old = self.vel_new
        if (self.vel_old ** 2) + (np.abs(self.hdif) * self.p_gravity) > 0:
            self.vel_new = math.sqrt((self.vel_old ** 2) + (np.abs(self.hdif) * self.p_gravity))
        else:
            self.vel_new = 0
        # print('vel', self.vel_new)

    def sediment_capacity(self):

        if np.abs(self.hdif) > self.p_minslope:
            hdif = self.hdif
        else:
            hdif = 0

        self.sed_cap = np.abs(hdif) * self.vel_new * self.water_new * self.p_capacity

        # print('sc parts', np.abs(hdif), self.vel_new, self.water_new, self.p_capacity)
        # sed_cap1 = self.sed_cap * 1

        if self.sed_cap < 0:
            self.sed_cap = 0
        if self.sed_cap > 1:
            self.sed_cap = self.p_capacity

        # print('hd:', hdif, 'sc1:', sed_cap1, 'sc2', self.sed_cap)

    def inertia_calc(self):
        self.inertia = self.vel_new * 0.1

    def splash_erosion(self, z, impervious=None):

        # the vicinity of row-col old
        vicinity_row_vector = np.array([0, -1, -1, 0, 1, 1, 1, 0, -1])
        vicinity_col_vector = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1])
        r_idx_old = list(self.row_old + vicinity_row_vector)
        c_idx_old = list(self.col_old + vicinity_col_vector)

        # SPLASH EROSION

        # try a fixed erosion rate
        self.eroded = 1e-6
        self.sed_new = self.sed_old + self.eroded

        for idx, (row, col) in enumerate(zip(r_idx_old, c_idx_old)):
            if impervious is None:

                if idx == 0:
                    z[row, col] -= self.eroded * 0.5
                else:
                    z[row, col] -= self.eroded * 0.5 / (len(r_idx_old) - 1)

            else:

                if impervious[row, col] == -999.99:
                    if idx == 0:
                        z[row, col] -= self.eroded * 0.5
                    else:
                        z[row, col] -= self.eroded * 0.5 / (len(r_idx_old) - 1)
                else:
                    if z[row, col] <= impervious[row, col]:
                        pass
                    else:
                        if idx == 0:
                            z[row, col] -= self.eroded * 0.5
                        else:
                            z[row, col] -= self.eroded * 0.5 / (len(r_idx_old) - 1)

        return z

    def erode_deposit(self, z, impervious=None):

        # the vicinity of row-col old
        vicinity_row_vector = np.array([0, -1, -1,  0,  1,  1,  1,  0, -1])
        vicinity_col_vector = np.array([0,  0,  1,  1,  1,  0, -1, -1, -1])
        r_idx_old = list(self.row_old + vicinity_row_vector)
        c_idx_old = list(self.col_old + vicinity_col_vector)
        # the vicinity of row-col new
        r_idx_new = list(self.row_new + vicinity_row_vector)
        c_idx_new = list(self.col_new + vicinity_col_vector)

        # EROSION
        if self.sed_old < self.sed_cap:
            # how much is eroded is a function of how much can be
            self.eroded = (self.sed_cap - self.sed_old) * self.p_erosion
            self.sed_new = self.sed_old + self.eroded

            for idx, (row, col) in enumerate(zip(r_idx_old, c_idx_old)):
                if impervious is None:

                    if idx == 0:
                        z[row, col] -= self.eroded * 0.5
                    else:
                        z[row, col] -= self.eroded * 0.5 / (len(r_idx_old) - 1)

                else:

                    if impervious[row, col] == -999.99:
                        if idx == 0:
                            z[row, col] -= self.eroded * 0.5
                        else:
                            z[row, col] -= self.eroded * 0.5 / (len(r_idx_old) - 1)
                    else:
                        if z[row, col] <= impervious[row, col]:
                            pass
                        else:
                            if idx == 0:
                                z[row, col] -= self.eroded * 0.5
                            else:
                                z[row, col] -= self.eroded * 0.5 / (len(r_idx_old) - 1)

            # print('erosion:', self.sed_new - self.sed_old)

        # DEPOSITION
        if self.sed_old >= self.sed_cap:
            self.deposited = (self.sed_old - self.sed_cap) * self.p_deposition
            self.sed_new = self.sed_old - self.deposited
            if self.sed_new < 0:
                self.sed_new = 0

            for idx, (row, col) in enumerate(zip(r_idx_new, c_idx_new)):
                if idx == 0:
                    z[row, col] += self.deposited * 0.5
                else:
                    z[row, col] += self.deposited * 0.5 / (len(r_idx_old) - 1)

            # print('deposition', self.sed_new)

        # STORE NEW AS OLD
        self.row_old = self.row_new
        self.col_old = self.col_new
        self.sed_old = self.sed_new

        return z

    def evaporation(self, z):
        self.water_old = self.water_new
        self.water_new = self.water_old * (1 - self.p_evaporation)

        if self.water_new <= self.p_evaporation:

            # the vicinity of row-col old
            vicinity_row_vector = np.array([0, -1, -1, 0, 1, 1, 1, 0, -1])
            vicinity_col_vector = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1])
            r_idx_old = list(self.row_old + vicinity_row_vector)
            c_idx_old = list(self.col_old + vicinity_col_vector)
            # the vicinity of row-col new
            r_idx_new = list(self.row_new + vicinity_row_vector)
            c_idx_new = list(self.col_new + vicinity_col_vector)

            for idx, (row, col) in enumerate(zip(r_idx_new, c_idx_new)):

                # deposit majority at center location
                if idx == 0:
                    z[row, col] += self.deposited * 0.5
                else:
                    z[row, col] += self.deposited * 0.5 / (len(r_idx_old) - 1)

        return z