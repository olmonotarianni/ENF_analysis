import numpy as np

# -----------------------------
# Maximal Independent Sets
# -----------------------------
def func_BK_MaxIS(int_matrix: np.ndarray) -> np.ndarray:
    """
    BKMAXIMAL: Find maximal independent sets using Bron–Kerbosch algorithm.
    
    Args:
        int_matrix (np.ndarray): adjacency (interference) matrix of the graph
    
    Returns:
        np.ndarray: Binary matrix where each column corresponds to 
                    a maximal independent set. If row i of column j is 1,
                    then vertex i participates in independent set j.
    """
    no_vertices = int_matrix.shape[0]
    M = []  # will collect maximal independent sets (binary vectors)

    P, S, T = [], [], list(range(no_vertices))
    _findIS(P, S, T, int_matrix, M, no_vertices)

    if len(M) == 0:
        return np.zeros((no_vertices, 0), dtype=int)

    return np.column_stack(M)


def _findIS(P, S, T, int_matrix, M, no_vertices):
    """Recursive helper function for Bron-Kerbosch maximal independent set."""
    if _check_end(S, T, int_matrix):
        for x in list(T):  # iterate over a copy since we modify P/S/T
            P.append(x)
            S_new = _remove_nbrs(S, x, int_matrix, removeX=False)
            T_new = _remove_nbrs(T, x, int_matrix, removeX=True)

            if not S_new and not T_new:
                # Found maximal independent set
                new_IS = _convert_set_to_bin(P, no_vertices)
                M.append(new_IS)
            elif S_new and not T_new:
                pass  # dead end
            else:
                _findIS(P, S_new, T_new, int_matrix, M, no_vertices)

            # Backtrack
            P.remove(x)
            S.append(x)


def _remove_nbrs(Sinp, x, int_matrix, removeX: bool):
    """Remove neighbors of x (and optionally x) from Sinp."""
    int_line = int_matrix[x, :]
    nbrs = [i for i, val in enumerate(int_line) if val == 1]
    if removeX:
        nbrs.append(x)
    return [v for v in Sinp if v not in nbrs]


def _convert_set_to_bin(Sin, length):
    """Convert list of vertices into binary membership vector."""
    Sout = np.zeros(length, dtype=int)
    Sout[Sin] = 1
    return Sout


def _check_end(S, T, int_matrix):
    """Check whether recursion should continue."""
    for s in S:
        E_k = _g_neighbors(int_matrix, s)
        if len(set(E_k).intersection(T)) == 0:
            return False
    return True


def _g_neighbors(int_matrix, n):
    """Return neighbors of node n in adjacency matrix int_matrix."""
    return [i for i, val in enumerate(int_matrix[n]) if val == 1]


# -----------------------------
# Maximal Cliques
# -----------------------------
def func_BK_MaxClique(int_matrix: np.ndarray) -> np.ndarray:
    """
    BK_MAXCLIQUE: Find maximal cliques using Bron-Kerbosch algorithm.
    
    Given a graph's adjacency (interference) matrix, calculates 
    the maximal cliques using the Bron–Kerbosch algorithm.
    
    Returns:
        np.ndarray: Binary matrix where each column corresponds to a maximal clique.
                    If row i of column j is 1, then vertex i participates in clique j.
    """
    # Complement of the graph
    int_new = np.abs(int_matrix - 1)
    np.fill_diagonal(int_new, 0)

    # Maximal independent sets of complement = maximal cliques
    return func_BK_MaxIS(int_new)