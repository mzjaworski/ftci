#include "../../include/ftci/interpreter/context.hpp"
#include "../../include/ftci/exception/program_halted.hpp"

mz::ftci::interpreter::context::context(const int32_t ir_count, const int32_t or_count, const int32_t gpr_count): ir_count(ir_count), or_count(or_count), gpr_count(gpr_count) {}

mz::ftci::interpreter::context& mz::ftci::interpreter::context::add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction) {
    is.add_instruction(instruction);
    return *this;
}

const std::vector<std::shared_ptr<mz::ftci::instruction::instruction>>& mz::ftci::interpreter::context::get_instructions() const {
    return is.get_instructions();
}

std::shared_ptr<mz::ftci::interpreter::program_state> mz::ftci::interpreter::context::interpret(const std::vector<float>& opcodes, const std::shared_ptr<mz::ftci::interpreter::program_state>& program_state) const {

    // fetch all registered instructions
    const auto& instructions = is.get_instructions();

    // verify that instruction set has at least one instruction
    if (instructions.empty())
        throw std::invalid_argument("instruction set is empty!");

    // find instruction consuming the most opcodes
    const auto widest_instruction_iterator = std::ranges::max_element(instructions,
        [](const auto& lhs, const auto& rhs) -> bool { return lhs->opcode_budget() < rhs->opcode_budget(); });
    const size_t widest_instruction = (*widest_instruction_iterator)->opcode_budget();

    // verify size of the widest instruction
    if (widest_instruction == 0)
        throw std::invalid_argument("widest instruction has invalid size of 0");

    // execute program
    try {
        while (program_state->pc < opcodes.size()) {
            // get next instruction
            const auto opcode = opcodes[program_state->pc++];
            const auto& instruction = is[opcode];

            // store current program counter and instruction budget
            const size_t current_program_counter = program_state->pc;
            const size_t instruction_budget = instruction->opcode_budget();

            // compute maximum expected program counter
            const size_t expected_program_counter = current_program_counter + instruction_budget;
            const size_t alignment_boundary = current_program_counter + widest_instruction;

            // verify that we have enough leftover opcodes to run this instruction
            if (expected_program_counter > opcodes.size())
                throw mz::ftci::exception::program_halted();

            // create constant span of instruction_budget width
            const std::span<const float>& opcode_range = {std::next(opcodes.cbegin(), static_cast<long>(current_program_counter)), instruction_budget};

            // execute instruction, adjust valid boundaries and compute function codomain
            is[opcode]->safe_execute(program_state, opcode_range);

            // store program counter after execution
            const size_t final_program_counter = program_state->pc;

            // check if pc points to a valid address
            if (final_program_counter > opcodes.size())
                throw mz::ftci::exception::program_halted();

            // check if pc after executing instruction is within its expected boundaries
            // if it isn't jump was performed, as a result we can't/shouldn't ensure proper alignment
            if (expected_program_counter >= final_program_counter)
                program_state->pc += alignment_boundary - final_program_counter;
        }
    } catch (const mz::ftci::exception::program_halted&) {}

    // return final state
    return program_state;
}

std::shared_ptr<mz::ftci::interpreter::program_state> mz::ftci::interpreter::context::interpret(const std::vector<float>& opcodes, const torch::Tensor& input, const std::optional<torch::Tensor>& data) const {

    // define factory functions
    const auto& ir_factory = [input, counter = 0]() mutable -> mz::ftci::storage::memory_register {
        return {input.clone(), std::format("IR[{}]", counter++)};
    };

    const auto& or_gpr_factory = [&input](const std::string& name) -> auto {
        const c10::Device device = input.device();
        const auto input_size = input.sizes();
        const auto input_type = input.scalar_type();

        // input must be at least 1D
        if (input_size == 0)
            throw std::invalid_argument("input tensor must be at least 1D");

        std::vector register_size(input_size.begin(), input_size.end());

        // if it's more than 1D, drop first dimension
        if (input_size.size() > 1) {
            register_size.erase(register_size.begin());
        }

        return [=, counter = 0]() mutable -> mz::ftci::storage::memory_register {
            return {torch::zeros(register_size).to(input_type).to(device), std::format("{}[{}]", name, counter++)};
        };
    };

    const auto& dst_factory = [&data, & input]() -> mz::ftci::storage::memory_register {
        return {data.value_or(torch::zeros({0}).to(input.scalar_type()).to(input.device())), "DT"};
    };

    // initialize program state
    auto ps = std::make_shared<program_state>(
        mz::ftci::storage::register_group(ir_count, ir_factory),
        mz::ftci::storage::register_group(or_count, or_gpr_factory("OR")),
        mz::ftci::storage::register_group(gpr_count, or_gpr_factory("GPR")),
        dst_factory(),
        mz::ftci::storage::status_registers(),
        0,
        mz::ftci::interpreter::statistics()
    );

    return interpret(opcodes, ps);
}
