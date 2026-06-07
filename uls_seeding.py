import torch
import torch.nn as nn
import numpy as np

def generate_coordinate_seeds(S, t, M):
    """
    Strict implementation of Proposition 1 & Equation (3).
    Analytically solves the quadratic layout equation using angular displacement Delta theta.
    """
    # Delta theta defined as 2*pi / M according to Page 4
    delta_theta = torch.tensor(2 * np.pi / M, dtype=torch.float32)
    cos_dt = torch.cos(delta_theta)
    sin_dt = torch.sin(delta_theta)
    sin2_dt = sin_dt ** 2

    # Inside the brackets of Equation (3)
    numerator_term = (t + cos_dt**2) - cos_dt * torch.sqrt((t + 1)**2 - (S**2) * sin2_dt)
    fraction_term = numerator_term / sin2_dt
    
    # Exact Discriminant from Equation (3)
    discriminant = (S ** 2) - 4 * fraction_term
    
    if torch.any(discriminant < 0):
        raise ValueError(f"Admissibility criterion violated: Delta(S, t) = {discriminant.item()} < 0. Adjust S or t.")
        
    # Real roots for coupled altitudes according to Equation (4)
    sqrt_delta = torch.sqrt(discriminant)
    omega = (S + sqrt_delta) / 2
    rho = (S - sqrt_delta) / 2
    
    # Physical boundary check (Page 4: omega^2 <= 1 and rho^2 <= 1)
    if omega**2 > 1.0 or rho**2 > 1.0:
        raise ValueError("Calculated altitudes exceed physical spherical boundaries [-1, 1).")
        
    return omega, rho, delta_theta

class UniformLatitudinalSeeding(nn.Module):
    """
    Implements Theorem 1 (Collapse Evasion) and Lemma 1 (Spectral Packing).
    Correctly projects altitudes (omega, rho) and phases onto S^2 clusters.
    """
    def __init__(self, num_classes, embedding_dim, S=0.0, t_mesh=0.5):
        super(UniformLatitudinalSeeding, self).__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        
        self.S = torch.tensor(S, dtype=torch.float32)
        self.t_mesh = torch.tensor(t_mesh, dtype=torch.float32)
        
        self.register_buffer('initial_prototypes', self._initialize_constellation())

    def _initialize_constellation(self):
        D = 3 * int(np.ceil(self.num_classes / 3))
        prototypes = torch.zeros((D, self.num_classes))
        
        # M is the number of points distributed along the latitudinal paths
        M_points = max(3, self.num_classes // 3)
        omega, rho, delta_theta = generate_coordinate_seeds(self.S, self.t_mesh, M=M_points)
        
        # Geometric coefficients for converting altitudes to R^3 spatial points
        r_omega = torch.sqrt(1.0 - omega**2)
        r_rho = torch.sqrt(1.0 - rho**2)
        
        for i in range(0, self.num_classes, 3):
            subspace_idx = i
            if subspace_idx + 2 < D:
                # Point 1 (Latitude omega, phase 0)
                prototypes[subspace_idx, i] = r_omega * torch.cos(torch.tensor(0.0))
                prototypes[subspace_idx + 1, i] = r_omega * torch.sin(torch.tensor(0.0))
                prototypes[subspace_idx + 2, i] = omega
                
                # Point 2 (Latitude rho, phase delta_theta)
                if i + 1 < self.num_classes:
                    prototypes[subspace_idx, i + 1] = r_rho * torch.cos(delta_theta)
                    prototypes[subspace_idx + 1, i + 1] = r_rho * torch.sin(delta_theta)
                    prototypes[subspace_idx + 2, i + 1] = rho
                    
                # Point 3 (Coupled structural layout mixing - Page 3/4)
                if i + 2 < self.num_classes:
                    prototypes[subspace_idx, i + 2] = r_omega * torch.cos(2 * delta_theta)
                    prototypes[subspace_idx + 1, i + 2] = r_omega * torch.sin(2 * delta_theta)
                    prototypes[subspace_idx + 2, i + 2] = omega
                    
        # Ensure exact unit-norm spherical constraints (S^(d-1))
        norms = torch.norm(prototypes, p=2, dim=0, keepdim=True)
        norms[norms == 0] = 1.0
        normalized_prototypes = prototypes / norms
        
        return normalized_prototypes[:, :self.num_classes]

    def get_initialization(self):
        return self.initial_prototypes


if __name__ == "__main__":
    print("--- Verifying CORRECTED ULS Coordinate Seed Generation ---")
    try:
        # S must be near 0 and t_mesh carefully tuned to satisfy the admissibility criteria
        S_test = torch.tensor(0.0) 
        t_test = torch.tensor(-0.2) # Negative thresholds for maximum dispersion (Theorem 1)
        
        w, r, dt = generate_coordinate_seeds(S_test, t_test, M=5)
        print("Proposition 1 execution successful.")
        print(f"Computed Omega Altitude: {w.item():.4f}, Rho Altitude: {r.item():.4f}")
        print(f"Verification (omega + rho = S): {w.item() + r.item():.4f} == {S_test.item():.4f}")
        
        uls = UniformLatitudinalSeeding(num_classes=15, embedding_dim=128, S=0.0, t_mesh=-0.2)
        prototypes = uls.get_initialization()
        print(f"\nTheorem 1 Execution successful.")
        print(f"Generated Prototype Constellation Matrix Shape: {prototypes.shape}")
        print(f"Verification of Spherical Norm: {torch.norm(prototypes[:, 0], p=2).item():.4f}")
    except Exception as e:
        print(f"Verification failed: {str(e)}")