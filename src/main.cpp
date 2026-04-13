#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>
#include <string>
#include <unordered_set>

#define TRAINING_DBG
//#undef TRAINING_DBG


// floating type
using FT = long double;

// 5 variable, 1 output in this case
struct DataSet {
  size_t columnCount, lineCount;
  std::vector<std::string> columnNames;
  std::vector<std::vector<FT> > data;

  DataSet() : columnCount(), lineCount(), data(0, std::vector<FT>(0)) {
  };

  void normalize() {
    // terrible cache locality
    std::vector<FT> means(columnCount);
    std::vector<FT> stddev(columnCount);
    for (size_t i{}; i < lineCount; ++i)
      for (size_t j{}; j < columnCount; ++j)
        means[j] += data[i][j];
    for (size_t j{}; j < columnCount; ++j)
      means[j] /= static_cast<FT>(lineCount);
    for (size_t i{}; i < lineCount; ++i)
      for (size_t j{}; j < columnCount; ++j)
        stddev[j] += (data[i][j] - means[j]) * (data[i][j] - means[j]);
    for (size_t j{}; j < columnCount; ++j)
      stddev[j] = std::sqrt(stddev[j] / static_cast<FT>(lineCount));
    for (size_t i{}; i < lineCount; ++i)
      for (size_t j{}; j < columnCount; ++j)
        data[i][j] = (data[i][j] - means[j]) / stddev[j];
  }

  friend std::istream &operator>>(std::istream &is, DataSet &ds) {
    std::string s, tmp;
    std::getline(is, s);
    std::stringstream ss(s);
    while (getline(ss, tmp, ','))
      ds.columnNames.push_back(tmp);
    ds.columnCount = ds.columnNames.size();
    while (getline(is, s)) {
      std::stringstream ss2(s);
      ds.data.emplace_back(ds.columnCount);
      for (size_t i{}; i < ds.columnCount; ++i) {
        getline(ss2, tmp, ',');
        // in this particular problem, we handle some categorical variables
        if (tmp == "Yes") [[unlikely]] {
          (*ds.data.rbegin())[i] = 1.0;
        } else if (tmp == "No")[[unlikely]] {
          (*ds.data.rbegin())[i] = 0.0;
        } else [[likely]]{
          (*ds.data.rbegin())[i] = stod(tmp);
        }
      }
    }
    ds.lineCount = ds.data.size();
    return is;
  }

  friend std::ostream &operator<<(std::ostream &os, const DataSet &ds) {
    os << "DataSet[" << ds.columnCount << 'x' << ds.lineCount << "]\n";
    for (const std::string &columnName: ds.columnNames) {
      os << columnName << " | ";
    }
    os << '\n';
    for (const auto &line: ds.data) {
      for (FT val: line) {
        os << val << ' ';
      }
      os << '\n';
      break;
    }
    return os;
  }
};


class MultipleLinearRegression {
  // assumes normalized features in test and train sets
  std::vector<FT> beta;
  DataSet &trainDataSet;
#ifdef TRAINING_DBG
  DataSet &testDataSet;
#endif
  // for cache locality
  std::vector<FT> y;

public:
  MultipleLinearRegression(DataSet &trainDataset, DataSet &testDataset) : beta(trainDataset.columnCount),
                                                                          trainDataSet(trainDataset),
#ifdef TRAINING_DBG
                                                                          testDataSet(testDataset),
#endif
                                                                          y(trainDataset.lineCount) {
    size_t y_column_index{trainDataset.columnCount - 1};
    for (size_t i{}; i < trainDataset.lineCount; ++i)
      y[i] = trainDataset.data[i][y_column_index];
    std::random_device rd{};
    std::mt19937 gen{rd()};
    std::normal_distribution<FT> d(0.0, 1.0);
    for (FT &b: beta) b = d(gen);
  }

  [[nodiscard]] FT predict(const std::vector<FT> &line) const {
    // last column in line is the target, not used for prediction
    FT result{};
    for (size_t i{1}; i < beta.size(); ++i)
      result += beta[i] * line[i - 1];
    return result + beta[0];
  }

  [[nodiscard]] FT computeError(const std::vector<FT> &predictions, const std::vector<FT> &labels) const {
    FT error{};
    for (size_t i{}; i < predictions.size(); ++i)
      error += (predictions[i] - labels[i]) * (predictions[i] - labels[i]);
    error /= static_cast<FT>(predictions.size());
    return error;
  }

  void gradientDescent(const std::vector<FT> &predictions, FT alpha = 0.1) {
    FT gradB{};
    for (size_t i{}; i < trainDataSet.lineCount; ++i)
      gradB += (predictions[i] - y[i]);
    gradB *= 2.0 / static_cast<FT>(trainDataSet.lineCount);
    beta[0] -= alpha * gradB;
    // assuming last column is the target
    for (size_t j{1}; j < beta.size(); ++j) {
      gradB = 0;
      for (size_t i{}; i < trainDataSet.lineCount; ++i)
        gradB += (predictions[i] - y[i]) * trainDataSet.data[i][j - 1];
      gradB *= 2.0 / static_cast<FT>(trainDataSet.lineCount);
      beta[j] -= alpha * gradB;
    }
  }

  void fitWithGradientDescent(const FT eps = 1e-10) {
    // randomInit later if 0 is not correct
    const size_t n{trainDataSet.lineCount};
    std::vector<FT> pred(n);
    for (size_t i{}; i < n; ++i)
      pred[i] = predict(trainDataSet.data[i]);
    FT prevError{computeError(pred, y)};
#ifdef TRAINING_DBG
    size_t k{};
    std::vector<FT> testLabels(testDataSet.lineCount);
    for (size_t i{}; i < testDataSet.lineCount; ++i)
      testLabels[i] = testDataSet.data[i][testDataSet.columnCount - 1];
    std::vector<FT> testPred(testDataSet.lineCount);
    for (size_t i{}; i < testDataSet.lineCount; ++i)
      testPred[i] = predict(testDataSet.data[i]);
    FT testError{computeError(testPred, testLabels)};
    std::cout << "[Training epoch " << ++k << "][MSE on test set: " << testError << "][MSE on train set:" << prevError
        << "]\n";
#endif
    gradientDescent(pred);
    for (size_t i{}; i < n; ++i)
      pred[i] = predict(trainDataSet.data[i]);
    FT error{computeError(pred, y)};
    FT alpha{1};
    // abs, but no need
    while (std::abs(prevError - error) >= eps) {
#ifdef TRAINING_DBG
      for (size_t i{}; i < testDataSet.lineCount; ++i)
        testPred[i] = predict(testDataSet.data[i]);
      testError = computeError(testPred, testLabels);
      std::cout << "[Training epoch " << ++k << "][MSE on test set: " << testError << "][MSE on train set:" << prevError
          << "]\n";
#endif
      gradientDescent(pred, alpha);
      alpha *= 0.99;
      for (size_t i{}; i < n; ++i)
        pred[i] = predict(trainDataSet.data[i]);
      prevError = error;
      error = computeError(pred, y);
    }
  }
};

// [0, end[ (end is excluded), assume end>=1
std::unordered_set<int> generateRandomIndices(const int end, const int count) {
  std::unordered_set<int> indices;
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<> distrib(0, end - 1);
  while (indices.size() != static_cast<size_t>(count))
    indices.insert(distrib(gen));
  return indices;
}

std::pair<DataSet, DataSet> split(const DataSet &ds, FT testRatio = 0.1) {
  DataSet trainDataSet, testDataSet;
  trainDataSet.columnNames = ds.columnNames;
  testDataSet.columnNames = ds.columnNames;
  size_t testCount{static_cast<size_t>(ds.lineCount * testRatio)};
  testDataSet.lineCount = testCount;
  trainDataSet.lineCount = ds.lineCount - testCount;
  testDataSet.columnCount = trainDataSet.columnCount = ds.columnCount;
  std::unordered_set<int> testIndices{
    // this function requires integers, sorry
    generateRandomIndices(static_cast<int>(ds.lineCount), static_cast<int>(testCount))
  };
  for (const int index: testIndices)
    testDataSet.data.push_back(ds.data[index]);
  for (int i{}; i < static_cast<int>(ds.lineCount); ++i)
    if (!testIndices.contains(i)) [[likely]] // since train data often larger than test data
        trainDataSet.data.push_back(ds.data[i]);
  return {trainDataSet, testDataSet};
}

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::cerr << "[No filename provided]\n";
    return EXIT_FAILURE;
  }
  std::string fileName{argv[1]};
  std::ifstream fileStream(fileName, std::ios::in);
  if (!fileStream.is_open()) {
    std::cerr << "[Invalid file name]\n";
    return EXIT_FAILURE;
  }
  DataSet ds;
  fileStream >> ds;
  ds.normalize();
  auto [trainDS, testDS] = split(ds);
  MultipleLinearRegression mlr(trainDS, testDS);
  mlr.fitWithGradientDescent();
  return EXIT_SUCCESS;
}
