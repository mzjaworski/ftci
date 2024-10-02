#include "../../include/ftci/storage/memory_register.hpp"
#include "../../include/ftci/utils/range.hpp"



mz::ftci::storage::memory_register::memory_register(const torch::Tensor& memory, const std::string& name): memory(memory), name(name), input_range(mz::ftci::utils::range::full_span<int64_t>(memory)) {}

void mz::ftci::storage::memory_register::dump() const {
	std::cout << std::format("# ------------------ {} ------------------ #", this->name) << std::endl;
	std::cout << "RANGE: "; this->input_range.dump();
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

const mz::ftci::storage::index_range& mz::ftci::storage::memory_register::get_range() const {
	return input_range;
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::set_range(const mz::ftci::storage::index_range& data) {
	input_range = data;
	return *this;
}
