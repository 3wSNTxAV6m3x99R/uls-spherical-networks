import torch
import torch.nn as nn
import numpy as np

def compute_theoretical_bound(num_classes, epsilon):
    """
    Computes the minimum target dimension d according to the 
    Johnson-Lindenstrauss bound in Remark 3 (Equation 13).
    """
    if epsilon <= 0 or epsilon >= 1:
        raise ValueError("Epsilon must be strictly in the range (0, 1).")
    
    numerator = 8 * np.log(num_classes)
    denominator = (epsilon ** 2) - (epsilon ** 3)
    
    return int(np.ceil(numerator / denominator))

class JohnsonLindenstraussProjection(nn.Module):
    """
    Implements Remark 3 (High-Dimensional Scaling via Isometric Random Projections).
    Constructs an orthogonal random subspace projection matrix \Gamma to compress 
    the prototype matrix from dimension D to target dimension d.
    """
    def __init__(self, ambient_dim, target_dim, seed=42):
        super(JohnsonLindenstraussProjection, self).__init__()
        self.ambient_dim = ambient_dim
        self.target_dim = target_dim
        self.seed = seed
        
        # Generate and register the orthogonal projection matrix Gamma as a persistent buffer
        self.register_buffer('gamma', self._generate_orthogonal_projection())

    def _generate_orthogonal_projection(self):
        """
        Generates an exact orthogonal random projection matrix scaled appropriately.
        Uses a local generator state to preserve global training determinism.
        """
        # Enforce determinism for the random projection grid generation
        g = torch.Generator()
        g.manual_seed(self.seed)
        
        # Step 1: Draw independent Gaussian samples using the local generator
        gaussian_matrix = torch.randn(self.target_dim, self.ambient_dim, generator=g)
        
        # Step 2: Use QR decomposition to enforce rigid orthogonality across the random subspace
        q, r = torch.linalg.qr(gaussian_matrix.t())
        gamma_matrix = q.t()  # Dimensions: [target_dim, ambient_dim]
        
        # Step 3: Proper isometric scaling for QR-based projections to preserve expected L2 norm
        # Since rows of Q are already orthonormal (norm=1), we scale by sqrt(D/d)
        scaling_factor = np.sqrt(self.ambient_dim / self.target_dim)
        return gamma_matrix * scaling_factor

    def forward(self, prototypes):
        """
        Applies the isometric linear mapping \Gamma onto the input high-dimensional prototypes.
        """
        # Equation 14 projection step
        compressed_prototypes = torch.mm(self.gamma, prototypes)
        
        # Re-enforce unit-norm spherical constraints (S^(d-1)) after reduction
        norms = torch.norm(compressed_prototypes, p=2, dim=0, keepdim=True)
        norms[norms == 0] = 1.0
        
        return compressed_prototypes / norms


# Quick verification execution block
if __name__ == "__main__":
    print("--- Verifying CORRECTED Johnson-Lindenstrauss Projections (Remark 3) ---")
    try:
        num_classes_test = 1000
        epsilon_test = 0.3
        
        min_d = compute_theoretical_bound(num_classes_test, epsilon_test)
        print(f"For C = {num_classes_test} classes and distortion epsilon = {epsilon_test}:")
        print(f"Theoretical guaranteed target dimension d must be >= {min_d}")
        
        D_ambient = 1002
        d_target = 768 
        
        print(f"\nInitializing projection matrix Gamma from D={D_ambient} down to d={d_target}...")
        jl_layer = JohnsonLindenstraussProjection(ambient_dim=D_ambient, target_dim=d_target, seed=42)
        
        # Create a mock high-dimensional prototype matrix with exact unit norms
        mock_prototypes = torch.randn(D_ambient, num_classes_test)
        mock_prototypes = mock_prototypes / torch.norm(mock_prototypes, p=2, dim=0, keepdim=True)
        
        # Execute the projection
        compressed_output = jl_layer(mock_prototypes)
        
        print("\nProjection execution completed successfully.")
        
        # Verify if pairwise Euclidean distances maintain structural bounds before final normalization override
        # We test raw isometric conservation of the projection matrix matrix
        raw_projection = torch.mm(jl_layer.gamma, mock_prototypes)
        orig_dist = torch.norm(mock_prototypes[:, 0] - mock_prototypes[:, 1]) ** 2
        comp_dist = torch.norm(raw_projection[:, 0] - raw_projection[:, 1]) ** 2
        
        print(f"\nPairwise Distance Verification (Before Spherical Truncation):")
        print(f"Original Distance squared:   {orig_dist.item():.4f}")
        print(f"Compressed Distance squared: {comp_dist.item():.4f}")
        
        empirical_epsilon = abs(comp_dist.item() - orig_dist.item()) / orig_dist.item()
        print(f"Empirical Distortion ratio:  {empirical_epsilon:.4f}")
        
        if empirical_epsilon <= epsilon_test:
            print("🔬 Success: Empirical distortion satisfies the Johnson-Lindenstrauss bound.")
        else:
            print("⚠️ Warning: Empirical distortion exceeds targeted epsilon.")
        
    except Exception as e:
        print(f"Verification failed: {str(e)}")