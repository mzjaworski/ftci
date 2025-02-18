#include "../../../../../include/ftci/instruction/derived/dynamic/neural/dsmcasualconv1d.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::DSMCASUALCONV1D::DSMCASUALCONV1D(const std::size_t max_in_reg, const std::size_t max_out_reg, const std::size_t max_kernel, const std::size_t max_dilation):
    instruction(7), max_in_reg(max_in_reg), max_out_reg(max_out_reg), max_kernel(max_kernel), max_dilation(max_dilation), stride(1) {}

void mz::ftci::instruction::DSMCASUALCONV1D::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_end = in_reg_start + in_reg;

    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg_start = static_cast<std::size_t>(std::abs(opcodes[3]));

    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[5])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    // use this information to shape parameter tensor correctly
    const torch::Tensor memory = ps->_dst[opcodes[6]];
    const std::size_t weights_end = (in_reg * out_reg * kernel_size);

    // extract weights and parameters of the convolution
    const torch::Tensor weights = memory.slice(0, 0, weights_end).view({static_cast<long>(out_reg), static_cast<long>(in_reg), static_cast<long>(kernel_size)});
    const torch::Tensor bias = memory.slice(0, weights_end, weights_end + out_reg);

    // assemble data tensor
    std::vector<torch::Tensor> data;
    data.reserve(in_reg);

    for (std::size_t i = in_reg_start; i < in_reg_end; ++i)
        data.push_back(ps->_gpr[i].get_data());

    torch::Tensor data_tensor = torch::stack(data).unsqueeze_(0);

    // compute convolutions
    data_tensor = torch::nn::functional::pad(data_tensor, torch::nn::functional::PadFuncOptions({static_cast<long>(padding), 0}));
    data_tensor = torch::nn::functional::conv1d(data_tensor, weights, torch::nn::functional::Conv1dFuncOptions().bias(bias).dilation(static_cast<long>(dilation)).stride(static_cast<long>(stride)));
    data_tensor = torch::mish(data_tensor).squeeze_(0);

    // write data back into correct registers
    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[out_reg_start + i].set_data(data_tensor[static_cast<long>(i)]);
}

void mz::ftci::instruction::DSMCASUALCONV1D::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t in_reg_start = static_cast<std::size_t>(std::abs(opcodes[1]));
    const std::size_t in_reg_end = in_reg_start + in_reg;

    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg_start = static_cast<std::size_t>(std::abs(opcodes[3]));

    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[5])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg);

    for (std::size_t i = in_reg_start; i < in_reg_end; ++i)
        ranges.push_back(ps->_gpr[i].get_range());

    storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(padding);

    intersection = intersection + storage::index_range(lower_bound, upper_bound);

    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[out_reg_start + i].set_range(intersection);
}

void mz::ftci::instruction::DSMCASUALCONV1D::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[4])) % (max_kernel + 1), static_cast<std::size_t>(3));

    const std::size_t total_memory = (in_reg * out_reg * kernel_size) + out_reg;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::DSMCASUALCONV1D::memory_budget() const {
    return (max_in_reg * max_out_reg * max_kernel) + max_out_reg;
}