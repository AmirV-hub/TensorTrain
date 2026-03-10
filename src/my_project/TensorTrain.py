import math
import torch
from typing import Tuple, List

class TensorTrain:
    """
    Класс тензорного поезда
    """

    def __init__(self, n_cores: int, eps: float, other: 'TensorTrain | None' = None) -> 'TensorTrain':
        """
        Инициализация тензорного поезда

        Parameters
        ----------
        rank: dict
            Словарь с рангами
        cores: dict
            Словарь с ядрами
        ndim: int
            Размерность
        """
        self.rank = []
        self.cores = []
        self.shape = []
        self.ndim = 0
        
    def __str__(self) -> str:
        output_lines = []

        output_lines.append("TensorTrain(")
        output_lines.append(f"  ndim={self.ndim},")
        output_lines.append(f"  ranks={self.rank},")
        output_lines.append("  cores=[")

        for i, core in enumerate(self.cores):
            core_repr = repr(core)
            core_repr = "\n      ".join(core_repr.splitlines())
            output_lines.append(f"    core[{i}]: {core_repr},")

        output_lines.append("  ]")
        output_lines.append(")")

        return "\n".join(output_lines)

    @staticmethod
    def truncation_rank(S: torch.Tensor, delta: float) -> int:
        remains_sum = 0
        for i in range(len(S) - 1, -1, -1):
            remains_sum += S[i] ** 2
            if remains_sum > delta ** 2:
                return i + 1

        return 1

    @staticmethod
    def delta_truncated_SVD(A: torch.Tensor, delta: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        U, S, Vt = torch.linalg.svd(A, full_matrices=False)
        r = TensorTrain.truncation_rank(S, delta)
        return U[:, :r], S[:r], Vt[:r, :], r

    @staticmethod
    def _TTSVD(A: torch.Tensor, accuracy: float) -> Tuple[List[int], List[torch.tensor]]:
        """
        По заданной точности возвращает список-ранг TT-разложения и список ядер Тензорного поезда согласно алгоритму TT-SVD
        """
        rank = []
        cores = []

        d: int = A.dim()
        self.ndim = d
        f_norm = torch.linalg.norm(A, ord='fro')
        delta = accuracy * f_norm / math.sqrt(d - 1)
        n = A.shape

        C = A.clone()
        rank.append(1)

        for k in range(1, d):
            C = torch.reshape(C, (rank[k - 1] * n[k], C.numel() // (rank[k - 1] * n[k])))

            U, S, Vt, r_new = TensorTrain.delta_truncated_SVD(C, delta)
            rank.append(r_new)

            cores.append(U.reshape((rank[k - 1], n[k], rank[k])))

            C = torch.diag(S) @ Vt

        rank.append(1)
        cores.append(C.reshape((rank[d - 1], n[-1], rank[d])))

        return rank, cores
    
    def decompose(self, A: torch.Tensor, n_cores: int, eps: float):
        dimensions = A.ndim

        if dimensions == 1:
            new_dimensions = math.log2(A.numel())
            shape = [2] * (new_dimensions)
            A_reshaped = torch.reshape(A, new_shape)
        elif dimensions == 2:
            new_dimesions = math.log2(A.size(0))
            new_shape = [4] * (new_dimensions)
            A_reshaped = torch.reshape(A, new_shape)

        self.ndim = A_reshaped.dim
        self.rank, self.cores = self._TTSVD(A_reshaped, eps)

    def __add__(self, other: 'TensorTrain') -> 'TensorTrain':
        d = self.ndim
        result = TensorTrain(self)

        result.cores[0] = torch.cat([self.cores[0], other.cores[0]], 1)

        for k in range(1, d - 1):
            result.rank[k] += other.rank[k]
            zeros_1 = torch.zeros(other.rank[k - 1], self.rank[k])
            zeros_2 = torch.zeros(self.rank[k - 1], other.rank[k])
            result.cores[k] = torch.cat([self.cores[k], zeros_2], 1)
            temp = torch.cat([zeros_1, other.cores[k]])

        result.cores[d - 1] = torch.cat([self.cores[d - 1], other.cores[d - 1]], 0)

        return result

    @staticmethod
    def dot_product(first: 'TensorTrain', second: 'TensorTrain') -> float:
        if first.shape != second.shape:
            raise ValueError(
                f"Невозможно вычислить скалярное произведение: у тензоров разные размерности {first.shape} и {second.shape}"
            )
  
        v = torch.zeros(first.rank[0] * second.rank[0], first.rank[1] * second.rank[1])
        for i_1 in range(0, first.shape[0]):
            v += torch.kron(first.cores[0][:, i_1, :], second.cores[0][:, i_1, :])
        
        for k in range(1, first.ndim):
            v_new = torch.zeros(first.rank[k] * second.rank[k], first.rank[k + 1] * second.rank[k + 1])
            for i_k in range(0, first.shape[k]):
                v_new += v @ torch.kron(first.cores[k][:, i_k, :], second.cores[k][:, i_k, :])

            v = v_new

        return v
    
    @staticmethod
    def frobenius_norm(A: 'TensorTrain') -> float:
        return math.sqrt(TensorTrain.dot_product(A, A))

    def round(self, accuracy: float):
        pass
        

    def norm(self):
        #TO DO
        pass

    def _compose(self) -> torch.Tensor:
        A = self.cores[0]
        for i in range(1, len(self.cores)):
            A = torch.tensordot(A, self.cores[i], dims=([A.dim() - 1], [0]))
        A = torch.squeeze(A, (0, -1))


    

def compute_error(A : torch.Tensor, G: TensorTrain) -> None:
    B = G.tensor()
    print(float(torch.linalg.norm(A - B, 'fro') / torch.linalg.norm(A, 'fro')))



if __name__ == '__main__':
    A = torch.rand(4, 4)
    TT_A = TensorTrain()
    TT_A.decompose(A, 0.001)