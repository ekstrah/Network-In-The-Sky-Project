import numpy as np
from math import abs
from scipy.optimize import least_squares


class LeaderNode:
    def __init__(self, drone_nodes, alt_config, range_noise_std=0.2, gnss_var=1.0, ins_var=0.25):
        """
        Initialises the leader.
        :param drone_nodes: a list of DroneNode objects
        :param range_noise_std: standard deviation for the range sensor
        :param gnss_var: GNSS variance (sigma²)
        :param ins_var: INS variance (sigma²)
        """
        self.drones = {drone.id: drone for drone in drone_nodes}
        self.alt_config = alt_config
        self.range_noise_std = range_noise_std
        self.gnss_var = gnss_var
        self.ins_var = ins_var
        
        if not alt_config:
            self.T = np.random.normal(2.0, 0.3) * np.sqrt(self.gnss_var + self.range_noise_std ** 2)  # Voting threshold (residual)
        else:
            self.T = 3 * np.sqrt(gnss_var + range_noise_std**2)
        # here we allow the thershold to vary when starting up
        # in alt its fixed.
        
        # also different: attack_simulation.py
        """
        #Threshold T = 3 * sqrt(var_GNSS + var_range)
        self.T = 3 * np.sqrt(gnss_var + range_noise_std**2)
        """

    def fuse_estimate(self, from_drone, to_drone):
        """
        Fusing: GNSS + range-based position estimation
        :param from_drone: observer
        :param to_drone: the drone being estimated
        :return: fused position estimate (NumPy array)
        """
        dij = from_drone.range_measurements[to_drone.id]
        xj_ins = from_drone.x_ins
        xi_prev = to_drone.prev_position

        direction = xi_prev - xj_ins
        norm = np.linalg.norm(direction)
        if norm == 0:
            return to_drone.z_gnss  # fallback

        x_range_est = xj_ins + (dij / norm) * direction

        if not self.alt_config:
            # Weight formula from the article
            var_range = self.range_noise_std ** 2
            alpha = np.clip(np.random.normal(0.4, 0.15), 0.1, 0.9)
        else:
            # Alternative Version: attack_simulator.py
            var_range = self.range_noise_std ** 2 # std^2 == variance
            alpha = var_range / (self.gnss_var + var_range) # how much to trust the var_range measurement

        return alpha * to_drone.z_gnss + (1 - alpha) * x_range_est

    def compute_votes(self):
        """
        All drones vote on the integrity of each other’s GNSS signals.
        :return: dictionary {i: [v1, v2, ..., vn]} where vj = ±1
        """
        votes = {i: [] for i in self.drones}
        for i in self.drones:
            for j in self.drones:
                if i == j:
                    continue
                fused = self.fuse_estimate(self.drones[j], self.drones[i])
                residual = np.linalg.norm(fused - self.drones[i].z_gnss)
                vote = 1 if residual <= self.T else -1
                votes[i].append(vote)
        return votes

    def detect_faulty_nodes(self, votes, f=1):
        """
        Determines which nodes are faulty based on the votes.
        :param votes: a dictionary of votes {i: [v1, v2, ..., vn]}
        :param f: the maximum number of faulty nodes
        :return: a set of IDs of faulty nodes
        """
        faulty_nodes = set()
        n = len(self.drones)
        for i, vlist in votes.items():
            if sum(vlist) <= -(n - f):
                faulty_nodes.add(i)
        return faulty_nodes

    def recover_positions(self, faulty_nodes):
        """
        Restores the positions of faulty drones based on the median of their neighbours’ estimates.
        :param faulty_nodes: a set of IDs of faulty drones
        :return: a dictionary {id: restored position}

        For every faulty drone, compute fused estimates of its position
        using information provided by all other drones.

        Then, calculate the coordinate-wise median of these estimates
        to obtain a robust consensus-based position estimate for the
        faulty drone.
        """
        recovered = {}
        for i in faulty_nodes:
            peer_estimates = []
            for j in self.drones:
                if i == j: continue
                peer_estimates.append(self.fuse_estimate(self.drones[j], self.drones[i]))
            recovered[i] = np.median(peer_estimates, axis=0)
        return recovered


    def step_consensus(self, f=1):
        """
        A complete SwarmRaft step: voting + recovery.
        :return: dictionary {drone_id: final_position (np.array)}
        """
        votes = self.compute_votes()
        faulty = self.detect_faulty_nodes(votes, f=f)
        recovered = self.recover_positions(faulty)

        final_positions = {}
        for i in self.drones:
            final_positions[i] = recovered[i] if i in recovered else self.drones[i].z_gnss
        return final_positions, faulty


class LeaderV2:
    def __init__(self, drone_nodes, alt_config, range_noise_std=0.2, gnss_var=1.0, ins_var=0.25, k=3.0):
        self.drones = {drone.id: drone for drone in drone_nodes}
        self.alt_config = alt_config
        self.range_noise_std = range_noise_std
        self.gnss_var = gnss_var
        self.ins_var = ins_var
        
        self.T = k * np.sqrt(gnss_var + range_noise_std**2)


    def fuse_estimate(self, from_drone, to_drone):
        dij = from_drone.range_measurements[to_drone.id]
        xj_ins = from_drone.x_ins
        xi_prev = to_drone.prev_position

        direction = xi_prev - xj_ins
        norm = np.linalg.norm(direction)
        if norm == 0:
            return to_drone.z_gnss  # fallback

        x_range_est = xj_ins + (dij / norm) * direction


        # Alternative Version: attack_simulator.py
        var_range = self.range_noise_std ** 2 # std^2 == variance
        alpha = var_range / (self.gnss_var + var_range) # how much to trust the var_range measurement

        return alpha * to_drone.z_gnss + (1 - alpha) * x_range_est

    def compute_votes(self):
        votes = {i: [] for i in self.drones}
        for i in self.drones:
            for j in self.drones:
                if i == j:
                    continue
                fused = self.fuse_estimate(self.drones[j], self.drones[i])
                residual = np.linalg.norm(fused - self.drones[i].z_gnss)
                vote = 1 if residual <= self.T else -1
                votes[i].append(vote)
        return votes

    def detect_faulty_nodes(self, votes, f=1):
        faulty_nodes = set()
        n = len(self.drones)
        for i, vlist in votes.items():
            if sum(vlist) <= -(n - f):
                faulty_nodes.add(i)
        return faulty_nodes

    def recover_positions(self, faulty_nodes, max_iter=3):
        verified_positions = np.zeros_like(self.reported_positions)
        deviations = np.zeros(self.n_drones)
        rel_deviations = np.zeros(self.n_drones)
        fault_flags = np.zeros(self.n_drones, dtype=bool)

        avg_distance = np.mean(self.distance_matrix[self.distance_matrix > 0])
        adaptive_epsilon = 5.0 + 2 * self.distance_noise_std + 0.02 * avg_distance
        
        recovered = {}
        for faulty_id in faulty_nodes:
            neighbors = [
                drone_id for drone_id in self.drones
                if drone_id != faulty_id and drone_id not in faulty_nodes
            ]

            if len(neighbors) < 3:
                neighbors = self.drones

            
            # começa o cagaçcal
            neighbors_reported_pos = []
            for d_id in neighbors:
                neighbors_reported_pos.append(self.drones[d_id].z_gnss)
            
            centroid = np.mean(self.reported_positions[neighbors], axis=0) # works if neighbours < 3
            p_est = centroid

            # or just: p_est = self.drones[faulty_id].z_gnss
            
            for _ in range(max_iter):
                def residual(p):
                    return np.array([np.linalg.norm(p - self.drones[i].z_gnss) - self.drones[i].range_measurements[faulty_id]
                                     for i in neighbors])
                
                res = least_squares(residual, p_est, loss="soft_l1", f_scale=5.0)
                new_p_est = res.x
                if np.linalg.norm(new_p_est - p_est) < 1e-3:
                    break
                p_est = new_p_est

            x_approx = p_est
            delta = np.linalg.norm(self.drones[faulty_id].z_gnss - x_approx)
            deviations[faulty_id] = delta
            mean_neighbor_dist = np.mean([self.drones[j].range_measurements[faulty_id] for j in neighbors])
            # note agora importa se fazemos drones[j].range[faulty] our drones[faulty].range[j] pq do noise
            # escolhemos aquela ordem para evitar o uso de data do faulty drone
            rel_deviations[faulty_id] = delta / (mean_neighbor_dist + 1e-6)

            # Final fault check
            adaptive_epsilon = 3
            if (delta > adaptive_epsilon):
                fault_flags[faulty_id] = True
                verified_positions[faulty_id] = x_approx
                recovered[faulty_id] = x_approx
            else:
                fault_flags[faulty_id] = False
                verified_positions[faulty_id] = self.drones[faulty_id].z_gnss
                recovered[faulty_id] = self.drones[faulty_id].z_gnss
            
            pass
        return recovered


    def step_consensus(self, f=1):
        votes = self.compute_votes()
        faulty = self.detect_faulty_nodes(votes, f=f)
        recovered = self.recover_positions(faulty)

        final_positions = {}
        for i in self.drones:
            final_positions[i] = recovered[i] if i in recovered else self.drones[i].z_gnss
        return final_positions, faulty



class LeaderComboed:
    """
    Uses the algorithm provided by the SwarmRaft paper for the recovery,
    but the more realistic presentation of the noises and interactions given by our Github repo.
    Also makes use of that alpha argument that was introduced in our Github repo.
    """

    
    def __init__(self, drone_nodes, range_noise_std=0.2, gnss_var=1.0, ins_var=0.25, k=3.0):
        self.drones = {drone.id: drone for drone in drone_nodes}
        self.range_noise_std = range_noise_std
        self.gnss_var = gnss_var
        self.ins_var = ins_var
        
        self.T = k * np.sqrt(gnss_var + range_noise_std**2)

    def fuse_estimate(self, from_drone, to_drone):
            """
            Are the distances reasonable. Use x_ins since it can't be spoofed by assumption.
            """
            return abs(np.linalg.norm(to_drone.z_gnss - from_drone.x_ins) - from_drone.range_measurements[to_drone])

    def compute_votes(self):
        votes = {i: [] for i in self.drones}
        for i in self.drones:
            for j in self.drones:
                if i == j:
                    continue
                
                residual = self.fuse_estimate(self.drones[j], self.drones[i])
                vote = 1 if residual <= self.T else -1
                votes[i].append(vote)
        return votes

    def detect_faulty_nodes(self, votes, f=1):
        faulty_nodes = set()
        n = len(self.drones)
        for i, vlist in votes.items():
            if sum(vlist) <= -(n - f):
                faulty_nodes.add(i)
        return faulty_nodes

    def recover_positions(self, faulty_nodes, max_iter=3):
        verified_positions = np.zeros_like(self.reported_positions)
        deviations = np.zeros(self.n_drones)
        rel_deviations = np.zeros(self.n_drones)
        fault_flags = np.zeros(self.n_drones, dtype=bool)

        avg_distance = np.mean(self.distance_matrix[self.distance_matrix > 0])
        adaptive_epsilon = 5.0 + 2 * self.distance_noise_std + 0.02 * avg_distance
        
        recovered = {}
        for faulty_id in faulty_nodes:
            neighbors = [
                drone_id for drone_id in self.drones
                if drone_id != faulty_id and drone_id not in faulty_nodes
            ]

            if len(neighbors) < 3:
                neighbors = self.drones

            
            # começa o cagaçcal
            neighbors_reported_pos = []
            for d_id in neighbors:
                neighbors_reported_pos.append(self.drones[d_id].z_gnss)
            
            centroid = np.mean(self.reported_positions[neighbors], axis=0) # works if neighbours < 3
            p_est = centroid
            # or just: p_est = self.drones[faulty_id].z_gnss
            
            for _ in range(max_iter):
                def residual(p):
                    return np.array([np.linalg.norm(p - self.drones[i].z_gnss) - self.drones[i].range_measurements[faulty_id]
                                     for i in neighbors])
                
                res = least_squares(residual, p_est, loss="soft_l1", f_scale=5.0)
                new_p_est = res.x
                if np.linalg.norm(new_p_est - p_est) < 1e-3:
                    break
                p_est = new_p_est

            x_approx = p_est
            delta = np.linalg.norm(self.drones[faulty_id].z_gnss - x_approx)
            deviations[faulty_id] = delta
            mean_neighbor_dist = np.mean([self.drones[j].range_measurements[faulty_id] for j in neighbors])
            # note agora importa se fazemos drones[j].range[faulty] our drones[faulty].range[j] pq do noise
            # escolhemos aquela ordem para evitar o uso de data do faulty drone
            rel_deviations[faulty_id] = delta / (mean_neighbor_dist + 1e-6)

            # Final fault check
            adaptive_epsilon = 3
            if (delta > adaptive_epsilon):
                fault_flags[faulty_id] = True
                verified_positions[faulty_id] = x_approx
                recovered[faulty_id] = x_approx
            else:
                fault_flags[faulty_id] = False
                verified_positions[faulty_id] = self.drones[faulty_id].z_gnss
                recovered[faulty_id] = self.drones[faulty_id].z_gnss
            
            pass
        return recovered


    def step_consensus(self, f=1):
        votes = self.compute_votes()
        faulty = self.detect_faulty_nodes(votes, f=f)
        recovered = self.recover_positions(faulty)

        final_positions = {}
        for i in self.drones:
            final_positions[i] = recovered[i] if i in recovered else self.drones[i].z_gnss
        return final_positions, faulty
