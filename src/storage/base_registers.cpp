#include "../../include/ftci/storage/base_registers.hpp"

mz::ftci::storage::base_registers::base_registers(std::string type): type(std::move(type)) {}

torch::Tensor& mz::ftci::storage::base_registers::operator[](const size_t index) {
    const size_t casted_index = index % registers.size();
    return registers[casted_index];
}

const std::vector<torch::Tensor>& mz::ftci::storage::base_registers::get_all() const {
  return registers;
}

void mz::ftci::storage::base_registers::dump() const {
    for (size_t i = 0; i < registers.size(); ++i) {
        std::cout << type << "[" << i << "]" << " = " << registers[i] << std::endl;
    }
}
