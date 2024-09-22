#include "../../include/ftci/storage/input_registers.hpp"

mz::ftci::storage::input_registers::input_registers(const int32_t count, const torch::Tensor& data): base_registers("IR") {
    registers.reserve(count);

    for (int index = 0; index < count; index++) {
        registers.push_back(data.clone());
    }
}
