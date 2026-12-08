#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdlib>
#include <ctime>
#include <mpi.h>

using namespace std;

// Варіант 16 (ЛР №4): C[i] = 1.6 * (A[i] * B[i])^2 - 0.5 * (A[i] * B[i]) + 0.08
inline double calcFormula(double a, double b) {
    double ab = a * b;
    return 1.6 * ab * ab - 0.5 * ab + 0.08;
}

int main(int argc, char** argv) {
    setlocale(LC_ALL, "ukr");
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 0;
    if (rank == 0) {
        cout << "Введiть N (10000..1000000): ";
        cin >> n;
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    vector<double> A, B, C_seq, C_par;
    double timeSeq = 0.0;

    if (rank == 0) {
        A.resize(n);
        B.resize(n);
        C_seq.resize(n);
        C_par.resize(n);

        srand(time(0));
        for (int i = 0; i < n; ++i) {
            A[i] = -10.0 + 20.0 * rand() / RAND_MAX;
            B[i] = -10.0 + 20.0 * rand() / RAND_MAX;
        }

        // Послідовна версія
        double t0 = MPI_Wtime();
        for (int i = 0; i < n; ++i) {
            C_seq[i] = calcFormula(A[i], B[i]);
        }
        timeSeq = MPI_Wtime() - t0;
    }

    // Паралельна версія (MPI)
    int localN = n / size;
    vector<double> localA(localN), localB(localN), localC(localN);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    MPI_Scatter(A.data(), localN, MPI_DOUBLE, localA.data(), localN, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatter(B.data(), localN, MPI_DOUBLE, localB.data(), localN, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < localN; ++i) {
        localC[i] = calcFormula(localA[i], localB[i]);
    }

    MPI_Gather(localC.data(), localN, MPI_DOUBLE, C_par.data(), localN, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double timePar = MPI_Wtime() - t1;

    if (rank == 0) {
        double totalSum = 0.0;
        for (int i = 0; i < n; ++i) {
            totalSum += C_par[i];
        }

       
        cout << fixed << setprecision(6);
        cout << "\n--- Результат обчислення полiнома C[i] ---\n";
        cout << "Перші три елементи масиву A:\n";
        for (int i = 0; i < 3; i++) {
            cout << "A[" << i << "] = " << A[i] << "\n";
        }

        cout << "Перші три елементи масиву B:\n";
        for (int j = 0; j < 3; j++) {
            cout << "B[" << j << "] = " << B[j] << "\n";
        }

        cout << "Перші три елементи масиву C:\n";

        for (int i = 0; i < 3; ++i) {
            cout << "C[" << i << "] = " << C_par[i] << "\n";
        }
        cout << "Загальна сума C: " << totalSum << "\n";

       
        cout << "Час (1 процес / послiдовно): " << timeSeq << " сек\n";
        cout << "Час (MPI, " << size << " процесiв):   " << timePar << " сек\n";
    }

    MPI_Finalize();
    return 0;
}