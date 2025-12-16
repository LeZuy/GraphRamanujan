"""
Near-Ramanujan Graph Dataset Generator
Generates high-quality expander graphs for deep learning research
"""

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh
from tqdm import tqdm
import pickle
import json
from math import gcd
from collections import defaultdict
import random
import time

class RamanujanDatasetGenerator:
    """Generator for near-Ramanujan graphs dataset"""
    
    def __init__(self, config):
        self.config = config
        self.n_range = config['n_range']
        self.d_range = config['d_range']
        self.total_size = config['total_graphs']
        self.quality_threshold = config.get('quality_threshold', 0.85)
        
        self.dataset = []
        self.stats = defaultdict(int)
        
    def generate(self):
        """Main generation pipeline"""
        print(f"{'='*70}")
        print(f"Near-Ramanujan Dataset Generator")
        print(f"{'='*70}")
        print(f"Target: {self.total_size:,} graphs")
        print(f"Nodes: {self.n_range}")
        print(f"Degree: {self.d_range}")
        print(f"Quality threshold: {self.quality_threshold:.2f}")
        print(f"{'='*70}\n")
        
        # Stage 1: Exact Ramanujan
        self._generate_exact_ramanujan()
        
        # Stage 2: Structured constructions
        self._generate_circulant_graphs()
        self._generate_cayley_graphs()
        
        # Stage 3: Random regular
        self._generate_random_regular()
        
        # Compute features
        self._compute_all_features()
        
        # Summary
        self._print_summary()
        
        return self.dataset
    
    def _generate_exact_ramanujan(self):
        """Generate exact Ramanujan graphs"""
        print("\n[Stage 1] Exact Ramanujan Graphs")
        print("-" * 70)
        
        count = 0
        
        # Paley graphs
        print("  Generating Paley graphs...")
        for q in range(5, 100):
            if not self._is_prime(q) or q % 4 != 1:
                continue
            
            n = q
            d = (q - 1) // 2
            
            if not (self.n_range[0] <= n <= self.n_range[1]):
                continue
            if not (self.d_range[0] <= d <= self.d_range[1]):
                continue
            
            try:
                G = self._construct_paley_graph(q)
                self._add_graph(G, 'Paley', {'q': q}, is_exact=True)
                count += 1
                print(f"   Paley({q}): n={n}, d={d}")
            except Exception as e:
                print(f"   Failed Paley({q}): {e}")
        
        # Margulis graphs
        print("\n  Generating Margulis graphs...")
        for m in range(2, 20):
            n = m * m
            d = 8
            
            if not (self.n_range[0] <= n <= self.n_range[1]):
                continue
            if not (self.d_range[0] <= d <= self.d_range[1]):
                continue
            
            try:
                G = self._construct_margulis_graph(m)
                self._add_graph(G, 'Margulis', {'m': m}, is_exact=True)
                count += 1
                print(f"    Margulis({m}): n={n}, d={d}")
            except Exception as e:
                print(f"    Failed Margulis({m}): {e}")
        
        print(f"\n  Total exact Ramanujan: {count} graphs")
        self.stats['exact_ramanujan'] = count
    
    def _generate_circulant_graphs(self):
        """Generate circulant graphs"""
        print("\n[Stage 2] Circulant Graphs")
        print("-" * 70)
        
        target = min(int(0.3 * self.total_size), 
                    (self.total_size - len(self.dataset)) // 3)
        count = 0
        attempts = 0
        max_attempts = target * 20
        
        pbar = tqdm(total=target, desc="  Generating")
        
        while count < target and attempts < max_attempts:
            attempts += 1
            
            n = random.randint(self.n_range[0], self.n_range[1])
            connection_set = self._generate_connection_set(n, self.d_range)
            
            if not connection_set:
                continue
            
            try:
                G = nx.circulant_graph(n, connection_set)
                
                if not self._is_regular(G):
                    continue
                
                d = G.degree()[0]
                if not (self.d_range[0] <= d <= self.d_range[1]):
                    continue
                
                gap_info = self._compute_spectral_gap(G)
                if gap_info and gap_info['quality'] >= self.quality_threshold:
                    self._add_graph(G, 'Circulant', 
                                   {'connection_set': connection_set}, 
                                   is_exact=False, gap_info=gap_info)
                    count += 1
                    pbar.update(1)
            except:
                continue
        
        pbar.close()
        print(f"  Generated {count} graphs ({attempts} attempts)")
        self.stats['circulant'] = count
    
    def _generate_cayley_graphs(self):
        """Generate Cayley graphs"""
        print("\n[Stage 3] Cayley Graphs")
        print("-" * 70)
        
        target = min(int(0.3 * self.total_size),
                    (self.total_size - len(self.dataset)) // 2)
        count = 0
        attempts = 0
        max_attempts = target * 20
        
        pbar = tqdm(total=target, desc="  Generating")
        
        while count < target and attempts < max_attempts:
            attempts += 1
            
            n = random.randint(self.n_range[0], self.n_range[1])
            generators = self._generate_cayley_generators(n, self.d_range)
            
            if not generators:
                continue
            
            try:
                G = self._construct_cayley_cyclic(n, generators)
                
                if not self._is_regular(G):
                    continue
                
                d = G.degree()[0]
                if not (self.d_range[0] <= d <= self.d_range[1]):
                    continue
                
                gap_info = self._compute_spectral_gap(G)
                if gap_info and gap_info['quality'] >= self.quality_threshold:
                    self._add_graph(G, 'Cayley_Cyclic',
                                   {'generators': generators},
                                   is_exact=False, gap_info=gap_info)
                    count += 1
                    pbar.update(1)
            except:
                continue
        
        pbar.close()
        print(f" Generated {count} graphs ({attempts} attempts)")
        self.stats['cayley'] = count
    
    def _generate_random_regular(self):
        """Generate random regular graphs"""
        print("\n[Stage 4] Random Regular Graphs")
        print("-" * 70)
        
        target = self.total_size - len(self.dataset)
        count = 0
        
        # Stratified sampling
        n_step = max(1, (self.n_range[1] - self.n_range[0]) // 10)
        n_values = list(range(self.n_range[0], self.n_range[1] + 1, n_step))
        d_values = list(range(self.d_range[0], self.d_range[1] + 1))
        
        total_configs = len(n_values) * len(d_values)
        samples_per_config = max(1, target // total_configs)
        
        print(f"  Target: {target} graphs")
        print(f"  Configs: {len(n_values)} n × {len(d_values)} d = {total_configs}")
        print(f"  Per config: ~{samples_per_config}")
        
        pbar = tqdm(total=target, desc="  Generating")
        
        for n in n_values:
            for d in d_values:
                if d >= n or (n * d) % 2 != 0:
                    continue
                
                for instance in range(samples_per_config):
                    if count >= target:
                        break
                    
                    try:
                        G = nx.random_regular_graph(d, n)
                        gap_info = self._compute_spectral_gap(G)
                        
                        if gap_info and gap_info['quality'] >= self.quality_threshold:
                            self._add_graph(G, 'Random_Regular',
                                           {'instance': instance},
                                           is_exact=False, gap_info=gap_info)
                            count += 1
                            pbar.update(1)
                    except:
                        continue
                
                if count >= target:
                    break
            
            if count >= target:
                break
        
        pbar.close()
        print(f"  Generated {count} graphs")
        self.stats['random_regular'] = count
    
    # ==================== Construction Methods ====================
    
    def _construct_paley_graph(self, q):
        """Construct Paley graph"""
        G = nx.Graph()
        G.add_nodes_from(range(q))
        
        # Quadratic residues
        residues = set()
        for i in range(1, q):
            residues.add((i * i) % q)
        
        # Edges
        for i in range(q):
            for j in range(i + 1, q):
                if (j - i) % q in residues:
                    G.add_edge(i, j)
        
        return G
    
    def _construct_margulis_graph(self, m):
        """Construct Margulis graph"""
        G = nx.Graph()
        
        for x in range(m):
            for y in range(m):
                v = (x, y)
                G.add_node(v)
                
                neighbors = [
                    ((x + 1) % m, y),
                    ((x - 1) % m, y),
                    (x, (y + 1) % m),
                    (x, (y - 1) % m),
                    ((x + 1) % m, (y + x) % m),
                    ((x - 1) % m, (y - x) % m),
                    ((x + 1) % m, (y + x + 1) % m),
                    ((x - 1) % m, (y - x - 1) % m),
                ]
                
                for neighbor in neighbors:
                    G.add_edge(v, neighbor)
        
        return G
    
    def _construct_cayley_cyclic(self, n, generators):
        """Construct Cayley graph on Z_n"""
        G = nx.Graph()
        G.add_nodes_from(range(n))
        
        for i in range(n):
            for g in generators:
                j = (i + g) % n
                G.add_edge(i, j)
        
        return G
    
    # ==================== Helper Methods ====================
    
    def _generate_connection_set(self, n, d_range):
        """Generate connection set for circulant"""
        strategies = [
            self._prime_offsets,
            self._coprime_offsets,
        ]
        
        strategy = random.choice(strategies)
        return strategy(n, d_range)
    
    def _prime_offsets(self, n, d_range):
        """Prime offsets"""
        primes = [p for p in range(2, n//2) if self._is_prime(p)]
        if not primes:
            return None
        k = random.randint(max(1, d_range[0]//2), 
                          min(len(primes), d_range[1]//2))
        return primes[:k] if k <= len(primes) else None
    
    def _coprime_offsets(self, n, d_range):
        """Coprime offsets"""
        coprimes = [i for i in range(1, n//2) if gcd(i, n) == 1]
        if not coprimes:
            return None
        k = random.randint(max(1, d_range[0]//2), 
                          min(len(coprimes), d_range[1]//2))
        return coprimes[:k] if k <= len(coprimes) else None
    
    def _generate_cayley_generators(self, n, d_range):
        """Generate Cayley generators"""
        coprimes = [i for i in range(1, n) if gcd(i, n) == 1]
        
        if len(coprimes) < d_range[0]//2:
            return None
        
        k = random.randint(max(1, d_range[0]//2), 
                          min(len(coprimes), d_range[1]//2))
        return random.sample(coprimes, k)
    
    def _compute_spectral_gap(self, G):
        """Compute spectral gap (optimized)"""
        try:
            n = G.number_of_nodes()
            d = G.degree()[0]
            
            # For very small graphs, use dense
            if n < 30:
                A = nx.adjacency_matrix(G).toarray()
                eigenvalues = np.linalg.eigvalsh(A)
                eigenvalues = sorted(eigenvalues, reverse=True)
            else:
                # For larger graphs, use sparse (much faster!)
                A = nx.adjacency_matrix(G).astype(float)
                # Only compute top 5 eigenvalues (much faster than all)
                k = min(5, n - 2)
                eigenvalues = eigsh(A, k=k, which='LA',
                                   return_eigenvectors=False,
                                   maxiter=1000,  # Limit iterations
                                   tol=1e-3)      # Lower tolerance for speed
                eigenvalues = sorted(eigenvalues, reverse=True)
            
            lambda_1 = eigenvalues[0]
            lambda_2 = eigenvalues[1] if len(eigenvalues) > 1 else lambda_1
            
            gap = lambda_1 - lambda_2
            ramanujan_bound = d - 2 * np.sqrt(d - 1)
            quality = gap / ramanujan_bound if ramanujan_bound > 0 else 0
            
            return {
                'lambda_1': float(lambda_1),
                'lambda_2': float(lambda_2),
                'spectral_gap': float(gap),
                'ramanujan_bound': float(ramanujan_bound),
                'quality': float(quality)
            }
        except Exception as e:
            # If computation fails, return None
            return None
    
    def _add_graph(self, G, construction, parameters, is_exact, gap_info=None):
        """Add graph to dataset"""
        n = G.number_of_nodes()
        d = G.degree()[0]
        
        if gap_info is None:
            gap_info = self._compute_spectral_gap(G)
        
        if gap_info is None:
            return
        
        self.dataset.append({
            'graph': G,
            'n': n,
            'd': d,
            'construction': construction,
            'parameters': parameters,
            'is_exact_ramanujan': is_exact,
            **gap_info
        })
    
    def _compute_all_features(self):
        """Compute additional features (optimized - skip expensive ones)"""
        print("\n[Final] Computing basic features...")
        print("  Note: Skipping diameter & algebraic_connectivity (too slow)")
        
        for item in tqdm(self.dataset, desc="  Processing"):
            G = item['graph']
            
            # Fast features only
            item['num_edges'] = G.number_of_edges()
            item['is_connected'] = nx.is_connected(G)
            
            # Skip diameter (too expensive O(n³))
            item['diameter'] = -1  # Not computed
            
            # Clustering is fast
            try:
                item['avg_clustering'] = nx.average_clustering(G)
            except:
                item['avg_clustering'] = 0.0
    
    def _print_summary(self):
        """Print summary"""
        print(f"\n{'='*70}")
        print(f"Dataset Complete")
        print(f"{'='*70}")
        
        print(f"\nTotal: {len(self.dataset):,} graphs")
        
        exact = sum(1 for d in self.dataset if d['is_exact_ramanujan'])
        print(f"  Exact Ramanujan: {exact} ({100*exact/len(self.dataset):.2f}%)")
        print(f"  Near-Ramanujan: {len(self.dataset)-exact} ({100*(len(self.dataset)-exact)/len(self.dataset):.2f}%)")
        
        print(f"\nBy Construction:")
        constructions = defaultdict(int)
        for d in self.dataset:
            constructions[d['construction']] += 1
        
        for cons, count in sorted(constructions.items(), key=lambda x: -x[1]):
            print(f"  {cons:20s}: {count:5,} ({100*count/len(self.dataset):5.2f}%)")
        
        print(f"\nSize:")
        n_vals = [d['n'] for d in self.dataset]
        d_vals = [d['d'] for d in self.dataset]
        print(f"  n: [{min(n_vals)}, {max(n_vals)}], mean={np.mean(n_vals):.1f}")
        print(f"  d: [{min(d_vals)}, {max(d_vals)}], mean={np.mean(d_vals):.1f}")
        
        print(f"\n Quality:")
        qualities = [d['quality'] for d in self.dataset]
        print(f"  Mean: {np.mean(qualities):.3f}")
        print(f"  Median: {np.median(qualities):.3f}")
        print(f"  Min: {np.min(qualities):.3f}")
        
        for threshold in [0.85, 0.90, 0.95]:
            count = sum(1 for q in qualities if q >= threshold)
            print(f" =>{threshold:.2f}: {count:5,} ({100*count/len(qualities):5.2f}%)")
    
    def _is_prime(self, n):
        """Check primality"""
        if n < 2:
            return False
        if n == 2:
            return True
        if n % 2 == 0:
            return False
        for i in range(3, int(n**0.5) + 1, 2):
            if n % i == 0:
                return False
        return True
    
    def _is_regular(self, G):
        """Check regularity"""
        degrees = [d for _, d in G.degree()]
        return len(set(degrees)) == 1
    
    def save(self, filename):
        """Save dataset"""
        print(f"\nSaving to {filename}...")
        
        with open(filename, 'wb') as f:
            pickle.dump(self.dataset, f)
        
        metadata = {
            'config': self.config,
            'size': len(self.dataset),
            'n_range': (min(d['n'] for d in self.dataset),
                       max(d['n'] for d in self.dataset)),
            'd_range': (min(d['d'] for d in self.dataset),
                       max(d['d'] for d in self.dataset)),
            'mean_quality': float(np.mean([d['quality'] for d in self.dataset])),
        }
        
        metadata_file = filename.replace('.pkl', '_metadata.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved: {filename}")
        print(f"Metadata: {metadata_file}")

def main():
    print("="*70)
    print("OPTIMIZED: Fast Near-Ramanujan Dataset Generator")
    print("="*70)
    print("\nPerformance Optimizations:")
    print("  + Skipping diameter computation (O(n³) - very slow)")
    print("  + Skipping algebraic connectivity (eigenvalue - slow)")
    print("  + Using sparse eigenvalue solver for large graphs")
    print("  + Lower tolerance for eigenvalue convergence")
    print()
    print("These features are NOT needed for training!")
    print()
    
    # Fast configuration
    config = {
        'total_graphs': 10000,
        'n_range': (15, 50),
        'd_range': (3, 8),
        'quality_threshold': 0.85,
        'random_seed': 42
    }
    
    print(f"Configuration:")
    print(f"  Target: {config['total_graphs']:,} graphs")
    print(f"  Node range: {config['n_range']}")
    print(f"  Degree range: {config['d_range']}")
    print(f"  Quality threshold: {config['quality_threshold']}")
    print()
    
    # Set seeds
    random.seed(config['random_seed'])
    np.random.seed(config['random_seed'])
    
    # Estimate time
    estimated_time = config['total_graphs'] * 0.5 / 60  # 0.5s per graph
    print(f"Estimated time: ~{estimated_time:.0f} minutes")
    print(f"   (vs ~{config['total_graphs'] * 646 / 3600:.1f} hours with old version!)")
    print()
    
    input("Press Enter to start generation...")
    
    # Generate
    start_time = time.time()
    
    generator = RamanujanDatasetGenerator(config)
    dataset = generator.generate()
    
    # Save
    output_file = './ramanujan_dataset_full.pkl'
    generator.save(output_file)
    
    elapsed = time.time() - start_time
    
    print(f"\n{'='*70}")
    print(f"Generation Complete!")
    print(f"{'='*70}")
    print(f"Time: {elapsed/60:.1f} minutes ({elapsed/len(dataset):.3f}s per graph)")
    print(f"File: {output_file}")
    print(f"Size: {len(dataset):,} graphs")
    print(f"\nDataset ready for training!")
    
    return dataset

if __name__ == "__main__":
    dataset = main()