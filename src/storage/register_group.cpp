#include "../../include/ftci/storage/register_group.hpp"
#include "../../include/ftci/utils/quantization.hpp"

// helper for initializing null_register memory with correct shape
torch::Tensor initialize_null_memory(const std::vector<mz::ftci::storage::memory_register>& registers) {
    std::vector<int64_t> max_shape;

    if (registers.empty())
        throw std::runtime_error("initialize_null_memory expects list of registers to not be empty");

    for (const auto& reg: registers) {
        const auto sizes = static_cast<torch::Tensor>(reg).sizes();

        const std::size_t rank = std::max(max_shape.size(), sizes.size());
        if (max_shape.size() < rank) max_shape.resize(rank, 0);

        for (std::size_t d = 0; d < sizes.size(); ++d) {
            max_shape[d] = std::max(max_shape[d], sizes[d]);
        }
    }

    return torch::zeros(max_shape, torch::TensorOptions().device(registers.back().get_data().device()));
}

mz::ftci::storage::register_group::register_group(const std::size_t number_of_registers, const std::function<memory_register()>& factory_function) {
    registers.reserve(number_of_registers);

    for (std::size_t index = 0; index < number_of_registers; index++) {
        registers.push_back(factory_function());
    }

    null_register = memory_register(initialize_null_memory(registers), "null");
}

mz::ftci::storage::register_group::register_group(const register_group& other): registers(other.registers.cbegin(), other.registers.cend()), null_register(memory_register(initialize_null_memory(registers), "null")) {}

mz::ftci::storage::register_group& mz::ftci::storage::register_group::operator=(const register_group& other) {
    registers = std::vector<memory_register>(other.registers.cbegin(), other.registers.cend());
    return *this;
}

mz::ftci::storage::memory_register& mz::ftci::storage::register_group::operator[](const std::size_t index) {
    const std::size_t casted_index = index % registers.size();
    return registers[casted_index];
}

mz::ftci::storage::memory_register& mz::ftci::storage::register_group::operator[](const float index) {
    // first lets quantize value
    const float quantized = mz::ftci::utils::quantization::deterministic(std::abs(index), 0.5f);

    // is it finite? - no means we map to temporary register full of zeros
    if (mz::ftci::utils::has_fraction<float, float>(quantized)) {
        null_register.value() = torch::zeros_like(null_register.value()); // this way externally we will always see zeros
        return null_register.value();
    }

    // access register directly
    return (*this)[static_cast<std::size_t>(quantized)];
}

const std::vector<mz::ftci::storage::memory_register>& mz::ftci::storage::register_group::get_all() const {
    return registers;
}

std::string mz::ftci::storage::register_group::dump() const {
    std::ostringstream output;
    for (std::size_t i = 0; i < registers.size(); ++i) {
        output << registers[i].dump();
    }
    return output.str();
}
