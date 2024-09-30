#include "../../include/ftci/storage/memory_register.hpp"

mz::ftci::storage::memory_register::memory_register(const torch::Tensor& memory, const std::string& name): memory(memory), name(name) {}

void mz::ftci::storage::memory_register::dump() const {
	std::cout << this->name << " = " << this->memory << std::endl;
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

torch::Tensor mz::ftci::storage::memory_register::get_data() const {
	return memory;
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::set_data(const torch::Tensor& data) {
	memory = data;
	return *this;
}