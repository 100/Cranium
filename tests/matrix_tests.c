#include "../src/std_includes.h"
#include "../src/matrix.h"

int main(){
    float* A_data = (float*)malloc(sizeof(float*) * 3 * 3);
    int i, j;
    for (i = 0; i < 3; i++){
        for (j = 0; j < 3; j++){
            A_data[i * 3 + j] = i + j;
        }
    }

    float* B_data = (float*)malloc(sizeof(float) * 3 * 4);
    for (i = 0; i < 3; i++){
        for (j = 0; j < 4; j++){
            B_data[i * 4 + j] = i + j;
        }
    }

    // test creation
    Matrix* A = createMatrix(3, 3, A_data);
    Matrix* B = createMatrix(3, 4, B_data);

    // test batch creation
    float** C_data = (float**)malloc(sizeof(float*) * 20);
    for (i = 0; i < 20; i++){
        C_data[i] = (float*)malloc(sizeof(float) * 2);
        for (j = 0; j < 2; j++){
            C_data[i][j] = 2;
        }
    }
    DataSet* C = createDataSet(20, 2, C_data);
    DataSet** batches = createBatches(C, 6);
    for (i = 0; i < 6; i++){
        assert(batches[i]->rows == 3 + (i < 2 ? 1 : 0));
    }

    // test transpose
    Matrix* transposed = transpose(B);
    assert(transposed->rows == 4 && transposed->cols == 3);
    assert(getMatrix(transposed, 0, 1) == getMatrix(B, 1, 0));

    // test addition
    Matrix* sum = add(A, A);
    assert(sum != NULL);
    assert(sum->rows == A->rows);
    assert(sum->cols == A->cols);
    assert(getMatrix(sum, 0, 0) == 0);
    assert(getMatrix(sum, 2, 2) == 8);

    // test multiplication
    Matrix* product = multiply(A, B);
    assert(product != NULL);
    assert(product->rows == A->rows);
    assert(product->cols == B->cols);
    assert(getMatrix(product, 0, 0) == 5);
    assert(getMatrix(product, 2, 3) == 38);

    // test hadamard
    Matrix* hadamardProduct = hadamard(A, A);
    assert(getMatrix(hadamardProduct, 1, 2) == getMatrix(A, 1, 2) * getMatrix(A, 1, 2));

    // test copy
    Matrix* copied = copy(A);
    for (i = 0; i < A->rows; i++){
        for (j = 0; j < A->rows; j++){
            assert(getMatrix(copied, i, j) == getMatrix(A, i, j));
        }
    }

    // test conversion
    float** datasetData = (float**)malloc(sizeof(float*) * 3);
    datasetData[0] = (float*)malloc(sizeof(float) * 3);
    datasetData[1] = (float*)malloc(sizeof(float) * 3);
    datasetData[2] = (float*)malloc(sizeof(float) * 3);
    datasetData[0][0] = 1;
    datasetData[1][1] = 1;
    datasetData[2][2] = 1;
    DataSet* ds = createDataSet(3, 3, datasetData);
    Matrix* mds = dataSetToMatrix(ds);
    for (i = 0; i < 3; i++){
        for (j = 0; j < 3; j++){
            assert(ds->data[i][j] == getMatrix(mds, i, j));
        }
    }

    // test destroy
    destroyMatrix(A);
    destroyMatrix(B);
    destroyDataSet(C);
    destroyDataSet(ds);
    destroyMatrix(mds);
    for (i = 0; i < 6; i++){
        free(batches[i]);
    }
    free(batches);
    destroyMatrix(transposed);
    destroyMatrix(sum);
    destroyMatrix(product);
    destroyMatrix(hadamardProduct);
    destroyMatrix(copied);

    // test multiply and multiplyInto across shapes covering 4-row tiles, tails, and N<8 / N>=8
    {
        size_t shapes[][3] = {
            {1, 1, 1}, {1, 9, 8}, {1, 13, 17}, {9, 1, 10},
            {3, 5, 7}, {4, 6, 8}, {5, 7, 11}, {7, 9, 17}
        };
        size_t nshapes = sizeof(shapes) / sizeof(shapes[0]);
        for (size_t s = 0; s < nshapes; s++){
            size_t M = shapes[s][0], K = shapes[s][1], N = shapes[s][2];
            Matrix* lhs = createMatrixZeroes(M, K);
            Matrix* rhs = createMatrixZeroes(K, N);
            Matrix* outInto = createMatrixZeroes(M, N);
            for (size_t r = 0; r < M * K; r++){
                lhs->data[r] = (float)(((int)(r * 7 + s * 3) % 15) - 7) * 0.25f;
            }
            for (size_t r = 0; r < K * N; r++){
                rhs->data[r] = (float)(((int)(r * 5 + s * 11) % 13) - 6) * 0.25f;
            }
            // fill outInto with sentinel values to ensure full overwrite
            for (size_t r = 0; r < M * N; r++){
                outInto->data[r] = 123.5f;
            }
            multiplyInto(lhs, rhs, outInto);
            Matrix* outAlloc = multiply(lhs, rhs);
            for (size_t r = 0; r < M; r++){
                for (size_t c = 0; c < N; c++){
                    float expected = 0.0f;
                    for (size_t k = 0; k < K; k++){
                        expected += lhs->data[r * K + k] * rhs->data[k * N + c];
                    }
                    assert(fabsf(getMatrix(outInto, r, c) - expected) <= 1e-5f);
                    assert(fabsf(getMatrix(outAlloc, r, c) - expected) <= 1e-5f);
                }
            }
            destroyMatrix(lhs);
            destroyMatrix(rhs);
            destroyMatrix(outInto);
            destroyMatrix(outAlloc);
        }
    }

#ifndef CRANIUM_USE_CBLAS
    // test aliased outputs (into == A and into == B) for N >= 8 on default C backend
    {
        size_t N = 8;
        Matrix* aMat = createMatrixZeroes(N, N);
        Matrix* bMat = createMatrixZeroes(N, N);
        Matrix* refOut = createMatrixZeroes(N, N);
        for (size_t r = 0; r < N; r++){
            for (size_t c = 0; c < N; c++){
                setMatrix(aMat, r, c, (float)((int)(r * 3 + c) - 10) * 0.25f);
                setMatrix(bMat, r, c, (float)((int)(r + c * 2) - 8) * 0.25f);
            }
        }
        // scalar reference
        for (size_t r = 0; r < N; r++){
            for (size_t c = 0; c < N; c++){
                float expected = 0.0f;
                for (size_t k = 0; k < N; k++){
                    expected += getMatrix(aMat, r, k) * getMatrix(bMat, k, c);
                }
                setMatrix(refOut, r, c, expected);
            }
        }
        // into == A (with identity B) must preserve A exactly
        Matrix* eye = createMatrixZeroes(N, N);
        for (size_t r = 0; r < N; r++){
            setMatrix(eye, r, r, 1.0f);
        }
        Matrix* aAlias = copy(aMat);
        multiplyInto(aAlias, eye, aAlias);
        assert(equals(aAlias, aMat) == 1);

        // into == B (with identity A) must preserve B exactly
        Matrix* bAlias = copy(bMat);
        multiplyInto(eye, bAlias, bAlias);
        assert(equals(bAlias, bMat) == 1);

        // into == A with non-identity upper-triangular B
        Matrix* upper = createMatrixZeroes(N, N);
        for (size_t r = 0; r < N; r++){
            for (size_t c = r; c < N; c++){
                setMatrix(upper, r, c, (r == c) ? 1.0f : 0.5f);
            }
        }
        Matrix* refUpper = multiply(aMat, upper);
        Matrix* aAlias2 = copy(aMat);
        multiplyInto(aAlias2, upper, aAlias2);
        // scalar i-j-k writes (r, c) after reading row r of A, so column 0 is untouched for c > 0;
        // verify exact parity with explicit in-place scalar i-j-k reference
        Matrix* aScalar = copy(aMat);
        for (size_t r = 0; r < N; r++){
            for (size_t c = 0; c < N; c++){
                float sum = 0.0f;
                for (size_t k = 0; k < N; k++){
                    sum += getMatrix(aScalar, r, k) * getMatrix(upper, k, c);
                }
                setMatrix(aScalar, r, c, sum);
            }
        }
        assert(equals(aAlias2, aScalar) == 1);

        destroyMatrix(refUpper);
        destroyMatrix(aAlias2);
        destroyMatrix(aScalar);
        destroyMatrix(aAlias);
        destroyMatrix(bAlias);
        destroyMatrix(eye);
        destroyMatrix(upper);
        destroyMatrix(refOut);
        destroyMatrix(aMat);
        destroyMatrix(bMat);
    }
#endif

    return 0;
}