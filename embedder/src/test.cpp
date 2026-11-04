#include <Embedder.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::cerr << "Usage : ./test_embedder <model.gguf> <text>\n";
    return 1;
  }

  Embedder embedder(argv[1]);

  auto embedding = embedder.embed(argv[2]);

  std::cout << "Dimension: " << embedding.size() << '\n';

  std::cout << "First values: ";
  for (size_t i = 0; i < std::min<size_t>(5, embedding.size()); ++i)
    std::cout << embedding[i] << ' ';

  float norm = 0.0f;
  for (float x : embedding)
    norm += x * x;

  std::cout << "\nNorm: " << std::sqrt(norm) << '\n';
  return 0;
}
