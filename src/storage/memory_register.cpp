//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../include/ftci/storage/memory_register.hpp"
#include "../../include/ftci/utils/range.hpp"

mz::ftci::storage::memory_register::memory_register(const torch::Tensor& memory, const std::string& name): memory(memory), name(name), input_range(mz::ftci::utils::range::full_span<int64_t>(memory)) {}

mz::ftci::storage::memory_register::memory_register(const memory_register& other): memory(other.memory.clone()), name(other.name), input_range(other.input_range) {}

std::string mz::ftci::storage::memory_register::dump() const {
	std::ostringstream output;
	output << std::format("# ------------------ {} ------------------ #", this->name) << std::endl;
	output << "RANGE: " << this->input_range.dump();
	output << "DATA: " << this->memory << std::endl;
	return output.str();
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::operator=(const torch::Tensor& data) {
	return set_data(data);
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::operator=(const mz::ftci::storage::memory_register& other) {
	return set_data(other.get_data());
}

mz::ftci::storage::memory_register::operator torch::Tensor() const {
	return get_data();
}

torch::Tensor mz::ftci::storage::memory_register::get_data(const std::optional<mz::ftci::storage::index_range>& range) const {
	const mz::ftci::storage::index_range& bounds = range.value_or(mz::ftci::utils::range::full_span<int64_t>(memory));

	// is the specified range overlapping?
	if (!mz::ftci::utils::range::contained<int64_t>(mz::ftci::utils::range::full_span<int64_t>(memory), bounds))
		throw std::invalid_argument("cannot get data due to non-overlapping indices!");

	return memory.index(mz::ftci::utils::range::to_slices<int64_t>(bounds));
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::set_data(const torch::Tensor& data, const std::optional<mz::ftci::storage::index_range>& range) {
	const mz::ftci::storage::index_range& bounds = range.value_or(mz::ftci::utils::range::full_span<int64_t>(memory));

	// is the specified range overlapping?
	if (!mz::ftci::utils::range::contained<int64_t>(mz::ftci::utils::range::full_span<int64_t>(memory), bounds))
		throw std::invalid_argument("cannot set data due to non-overlapping indices!");

	// more complex than just calling _copy, but it allows us to track gradients correctly
	auto memory_copy = memory.clone();
	memory_copy.index(mz::ftci::utils::range::to_slices<int64_t>(bounds)) = data;
	memory = memory_copy;

	return *this;
}

const mz::ftci::storage::index_range& mz::ftci::storage::memory_register::get_range() const {
	return input_range;
}

mz::ftci::storage::memory_register& mz::ftci::storage::memory_register::set_range(const mz::ftci::storage::index_range& range) {
	input_range = range;
	return *this;
}
