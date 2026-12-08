import numpy as np


class DroneNode:
    def __init__(self, drone_id, x_true, gnss_noise_std=1.0, ins_noise_std=0.5):
        """
        Drone initialisation:
        :param drone_id: the drone’s unique identifier
        :param x_true: the drone’s true position (np.array, 2- or 3-dimensional)
        :param gnss_noise_std: the standard deviation of GNSS noise
        :param ins_noise_std: the standard deviation of INS noise
        """
        self.id = drone_id
        self.x_true = np.array(x_true)  # Ground truth position
        self.z_gnss = self.x_true + np.random.normal(0, gnss_noise_std, size=self.x_true.shape)  # GNSS measurement
        # as in the paper, we say that GNSS has some noise in their measurements that displaces x_true

        # Simulating the ‘previous step’ and the drone’s movement
        self.prev_position = self.x_true - np.random.normal(0, 1.0, size=self.x_true.shape) # slighly behind in every component, each entry is different in range 0, 1.0
        delta_u = self.x_true - self.prev_position
        self.x_ins = (self.prev_position + delta_u) + np.random.normal(0, ins_noise_std, size=self.x_true.shape)  # INS estimate
        # (self.prev_position + delta_u) = self.x_true
        # again, INS is noisy because of the accelerators/gyroscopes and accumulating drift

        self.range_measurements = {}  # {other_id: measured_distance}
        self.fused_estimates = {}     # {other_id: fused estimate of other drone's position}

    def measure_range_to(self, other_drone, range_noise_std=0.2):
        """
        Measures the distance to another drone, taking noise int        
        :param range_noise_std: the standard deviation of the distance measurement noiseo account
        :param other_drone: a DroneNode object
        """
        true_distance = np.linalg.norm(self.x_true - other_drone.x_true)
        noisy_distance = true_distance + np.random.normal(0, range_noise_std) 
        # again, measurement noise because of RISS
        self.range_measurements[other_drone.id] = noisy_distance

    def __repr__(self):
        return f"<DroneNode id={self.id}, true={self.x_true}, gnss={self.z_gnss}, ins={self.x_ins}>"

"""
Currently, the DroneNode class represents only one single timestep, since we only
set the current position and the previous one.
"""

class DroneV2:
    def __init__(self, drone_id, x_true, fault_offset=None, gnss_noise_std=1.0, ins_noise_std=0.5):
        self.id = drone_id
        self.x_true = np.array(x_true)
        self.z_gnss = self.x_true + np.random.normal(0, gnss_noise_std, size=self.x_true.shape)
        
        self.prev_position = self.x_true - np.random.normal(0, 1.0, size=self.x_true.shape) 
        delta_u = self.x_true - self.prev_position
        self.x_ins = (self.prev_position + delta_u) + np.random.normal(0, ins_noise_std, size=self.x_true.shape)

        if fault_offset is not None:
            self.z_gnss += fault_offset # gnss has been spoofed

        self.range_measurements = {}  # {other_id: measured_distance}
        self.fused_estimates = {}     # {other_id: fused estimate of other drone's position}

    def measure_range_to(self, other_drone, range_noise_std=0.2):
        true_distance = np.linalg.norm(self.x_true - other_drone.x_true)
        noisy_distance = true_distance + np.random.normal(0, range_noise_std) 
        self.range_measurements[other_drone.id] = noisy_distance

    def __repr__(self):
        return f"<DroneNode id={self.id}, true={self.x_true}, gnss={self.z_gnss}, ins={self.x_ins}>"