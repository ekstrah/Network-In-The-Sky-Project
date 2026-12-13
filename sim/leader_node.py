"""
This file stores different versions on how the consensus algorithm could look like,
based on the given GitHub's and SwarmRaft paper.

These classes then get wrapped around the leader_wrapper.py file and get plugged into the 
swarm_app as the Verification Protocols.
"""

import numpy as np

from scipy.optimize import least_squares

class LeaderMadhwal:
    """This version is taken from https://github.com/yashmadhwal/SwarmRaft/tree/main.
    In this GitHub Repo, the LeaderNode is defined more than once, hence the use of an alt_config
    parameter in this class. The Repo uses different configurations in different files.
    The reason behind that is not quite clear.
    """

    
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

class LeaderPaper:
    """This version is taken from https://github.com/kapeldev/SwarmRaft.
    This is the implementation provided by the SwarmRaft paper itself.
    We wrap the behaviour in this class to make it more readable and accessible.
    The datastructures are different and in tune with LeaderMadhwal, but the logic remains unchanged.

    NOTE:
    The paper's implementation does not differentiate GNSS and INS. For this class, we treat 
    GNSS as the single source of information for positioning. GNSS mimics the behaviour of
    the reported_position variables in the file Swarm_Drone_Algorithm_Verification.py (see repo in link).

    The recovered dict is preferred over the verified numpy array used in the repo to keep
    consistency across the codebase.
    """
        
    def __init__(self, drone_nodes):
        self.drones = {drone.id: drone for drone in drone_nodes}
        self.n_drones = len(self.drones)

    def verify_all_positions(self, tol=0, max_iter=3):
        verified_positions = np.zeros_like(self.reported_positions)
        deviations = np.zeros(self.n_drones)
        rel_deviations = np.zeros(self.n_drones)
        fault_flags = np.zeros(self.n_drones, dtype=bool)
        recovered = {}
        faulty_nodes = []

        """
        The paper uses adaptive_epsilon = 3 in the end.
        
        avg_distance = np.mean(self.distance_matrix[self.distance_matrix > 0])
        ranges = [d for drone in self.drones for d in drone.range_measurements.values()]
        avg_distance = np.mean(ranges)
        adaptive_epsilon = 5.0 + 2 * self.distance_noise_std + 0.02 * avg_distance
        """
        
        # [VOTING]
        for A in range(self.n_drones):
            neighbors = [i for i in range(self.n_drones) if i != A]
            votes = 0
            for B in neighbors:
                dist_from_positions = np.linalg.norm(self.drones[A].z_gnss - self.drones[B].z_gnss)
                dist_reported = self.drones[A].range_measurements[B]
                votes += 1 if abs(dist_from_positions - dist_reported) < tol else -1
            if votes < 0:
                faulty_nodes.append(A)
                fault_flags[A] = True
            verified_positions[A] = self.reported_positions[A]

        # [MULTILATERATION OF FLAGGED NODES WITH NON-FAULTY NEIGHBOURS]
        for faulty_id in faulty_nodes:
            neighbors = [
                drone_id for drone_id in self.drones
                if drone_id != faulty_id and drone_id not in faulty_nodes
            ]

            if len(neighbors) < 3:
                neighbors = self.drones

            neighbors_reported_pos = []
            for d_id in neighbors:
                neighbors_reported_pos.append(self.drones[d_id].z_gnss)
            
            p_est = self.drones[faulty_id].z_gnss

            """
            The paper commented this part out.

            centroid = np.mean(self.reported_positions[neighbors], axis=0) # works if neighbours < 3
            p_est = centroid
            """
            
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
            mean_neighbor_dist = np.mean([self.drones[faulty_id].range_measurements[j] for j in neighbors])
            """
            NOTE: 
            The paper decides to use the distance measurements from the known faulty node to
            potentially honest neighbours. Calculating the mean_dist in this way implies that 
            we are trusting a known faulty node to compute/report the correct range_measurements.
            Might work with the assumptions from paper, but does not seem realistic.
            """
            
            """
            The repo defines this variable, but does not use it.

            rel_deviations[faulty_id] = delta / (mean_neighbor_dist + 1e-6)
            """

            # [FINAL FAULT CHECK]
            adaptive_epsilon = 3
            if (delta > adaptive_epsilon):
                fault_flags[faulty_id] = True
                verified_positions[faulty_id] = x_approx
                recovered[faulty_id] = x_approx
            else:
                fault_flags[faulty_id] = False
                verified_positions[faulty_id] = self.drones[faulty_id].z_gnss
                recovered[faulty_id] = self.drones[faulty_id].z_gnss

        return recovered

class LeaderHybrid:
    """This class is a best of both worlds approach and combines the more
    realistic modelling of the LeaderMadhwal with a modified version of the 
    verification algorithm provided by the LeaderPaper. 
    We keep the signature of the functions in tune with LeaderMadhwal, but 
    many of the individual calculations are different.

    NOTE: MAJOR ASSUMPTIONS
    (-) we assume INS can not be spoofed since it is a gyroscope based measurement.
        It can be inaccurate, but not spoofed.
    (-) for now, we also assume that the internode distances can be noisy, but not spoofed
    ==> GNSS as the target for spoofing attacks

    Key Changes:
    (-) modelling the GNSS and INS separately (assigning indipendent noise)
    (-) allowing the internode measurements to be noisy
    (-) use of the more sophisticated consensus algorithm based on the LeaderPaper
        instead of median approach of LeaderMadhwal 
    (-) we allow INS to become less thrustworthy over time, creating a more realistic behaviour
    """

    
    def __init__(self, drone_nodes, range_noise_std=0.2, gnss_var=1.0, ins_var=0.25, k=3.0):
        self.drones = {drone.id: drone for drone in drone_nodes}
        self.range_noise_std = range_noise_std
        self.gnss_var = gnss_var
        self.ins_var = ins_var
        
        self.T = k * np.sqrt(gnss_var + range_noise_std**2)

    def _ins_var(self, drone):
        """
        Take into account how trustworthy INS is at the given timestep.
        """
        return self.ins_var + self.drift_var_rate * drone.steps_since_reset

    def _fused_anchor(self, d):
        """
        Mixing INS and GNSS to reduce the variance of both models.
        Specially helpful in Fallback case.
        """
        vg, vi = self.gnss_var, self._ins_var(d)
        w = vi / (vg + vi)
        return w * d.z_gnss + (1 - w) * d.x_ins

    def distance_estimate(self, from_drone, to_drone):
            """
            Are the distances reasonable. Use INS info since it can't be spoofed by assumption.
            """
            return abs(np.linalg.norm(to_drone.z_gnss - from_drone.x_ins) - from_drone.range_measurements[to_drone])

    def compute_votes(self):
        votes = {i: [] for i in self.drones}
        for i in self.drones:
            for j in self.drones:
                if i == j:
                    continue
                
                residual = self.distance_estimate(self.drones[j], self.drones[i])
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

    def _linear_init(self, A, r):
        # ||p - a_k||^2 = r_k^2; subtract the k=0 equation
        a0, r0 = A[0], r[0]
        M = 2 * (A[1:] - a0)
        b = r0**2 - r[1:]**2 + np.sum(A[1:]**2, axis=1) - np.sum(a0**2)
        p, _, rank, _ = np.linalg.lstsq(M, b, rcond=None)
        return p if rank == A.shape[1] else A.mean(axis=0)   # fall back to centroid

    def recover_positions(self, faulty_nodes, max_iter=3):
        verified_positions = np.zeros_like(self.reported_positions)
        deviations = np.zeros(self.n_drones)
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

            neighbors_reported_pos = []
            for d_id in neighbors:
                #neighbors_reported_pos.append(self.drones[d_id].z_gnss)
                neighbors_reported_pos.append(self._fused_anchor(self.drones[d_id]))


            # [COMPUTE A GOOD INITIALIZER FOR THE LEAST SQUARES]
            A = np.array([self.drones[d].z_gnss for d in neighbors])
            r = np.array([self.drones[d].range_measurements[faulty_id] for d in neighbors])
            starts = [self._linear_init(A, r), self.drones[faulty_id].x_ins, A.mean(axis=0)]   # candidate starting guesses
            best = min((least_squares(residual, s, ...) for s in starts),   # refine each with the real solver
                    key=lambda res: res.cost)                            # keep the best fit
            
            p_est = best
            #centroid = np.mean(self.reported_positions[neighbors], axis=0) # works if neighbours < 3
            #p_est = centroid
            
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
            """
            Use the internode measurement from the (hopefully) honest neighbour instead of using the 
            faulty node's measurement (as in LeaderPaper).
            """
            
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



    