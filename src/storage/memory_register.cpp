#include "../../include/ftci/storage/memory_register.hpp"

template <typename T> requires std::is_arithmetic_v<T>
std::string serialize(const std::vector<T>& vec) {
	std::string result = "{";

	for (size_t i = 0; i < vec.size(); ++i) {
		result += std::to_string(vec[i]); // not very efficient

		if (i < vec.size() - 1) {
			result += ", ";
		}
	}

	result += "}";
	return result;
}

mz::ftci::storage::memory_register::memory_register(const torch::Tensor& memory, const std::string& name): memory(memory), name(name) {
	std::vector<int64_t> shape = memory.sizes().vec();
	std::vector<int64_t> zeros(shape.size(), 0);
	std::vector<int64_t> end_indices;

	for (const auto& dim_size : shape) {
		end_indices.push_back(dim_size - 1);
	}

	input_range = std::make_tuple(zeros, end_indices);
}

void mz::ftci::storage::memory_register::dump() const {
	std::cout << std::format("# ------------------ {} ------------------ #", this->name) << std::endl;
	std::cout << "RANGE: [" << serialize(std::get<0>(input_range)) << ", " << serialize(std::get<1>(input_range)) << "]" << std::endl;
	std::cout << "DATA: " << this->memory << std::endl;
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::operator=(const torch::Tensor& data) {
  	memory = data;
	return *this;
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::operator=(const mz::ftci::storage::memory_register& other) {
	memory = other.get_data();
	return *this;
}

mz::ftci::storage::memory_register::operator torch::Tensor() const {
	return memory;
}

const torch::Tensor& mz::ftci::storage::memory_register::get_data() const {
	return memory;
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::set_data(const torch::Tensor& data) {
	memory = data;
	return *this;
}

const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& mz::ftci::storage::memory_register::get_range() const {
	return input_range;
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::set_range(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& data) {
	input_range = data;
	return *this;
}
