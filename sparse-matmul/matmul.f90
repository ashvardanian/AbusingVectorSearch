!> Multiplies A by a matrix B on an SSD, reading only the rows of B close to each row of A.
!>
!> C = A @ B.T has an entry for every pair of rows, far more numbers than A and B hold together.
!> USearch walks a graph on the SSD towards the largest entries of every row, and returns the
!> ones it computed on the way as a sparse matrix.
!>
!> - `build` links the rows of B into graphs, one after another, each small enough for memory.
!> - `multiply` computes the sparse C, and saves it as compressed sparse rows.
!>
!> Both let USearch choose the number of threads, unless the last argument is one.
!>
!> Inputs start with two 32-bit counts, of rows and columns, and hold `f16` or `bf16` numbers,
!> which travel as 16-bit integers. Fortran stores columns together, so row `i` of B is `b(:, i)`.
!> The result starts with three 64-bit counts, of rows, columns and entries. Then come the 64-bit
!> offsets of all rows and the end, the `i32` column of every entry, and its `f32` value. Offsets
!> and columns count from zero, like in C, and the entries of a row keep the order of the walk.
!>
!>     cmake -B build_release && cmake --build build_release --target matmul_fortran
!>     build_release/matmul_fortran build base.10M.f16.bin 10000000 f16 base.10M.safegraphs.json
!>     build_release/matmul_fortran multiply query.10K.f16.bin 1000 f16 base.10M.safegraphs.json result.csr
!>
!> File: sparse-matmul/matmul.f90
!> Author: Ash Vardanian
!> Date: December 24, 2026
program matmul_from_ssd
    use, intrinsic :: iso_c_binding, only: c_char, c_f_pointer, c_int, c_loc, c_ptr, c_size_t
    use, intrinsic :: iso_fortran_env, only: int16, int32, int64, real32, real64, error_unit
    use usearch
    implicit none (type, external)

    !> Rows of B linked into one graph, which takes 12.8 GB of memory for 1,024 columns.
    integer, parameter :: rows_per_part_k = 2500000

    !> Rows of B read from its file at once, as the graph keeps a copy of its own.
    integer, parameter :: rows_per_insertion_k = 100000

    !> Limits the table that finds rows of B by their numbers, with about 11 bytes for each.
    integer(c_size_t), parameter :: max_key_table_bytes_k = 4_c_size_t * 2_c_size_t**30

    !> Candidates a walk keeps in sight, as more make it slower and more accurate.
    integer(c_size_t), parameter :: graph_expansion_k = 256

    if (argument(1) == "build" .and. any(command_argument_count() == [5, 6])) then
        call build(argument(2), parse_count(argument(3)), parse_scalar(argument(4)), argument(5), parse_threads(6))
    else if (argument(1) == "multiply" .and. any(command_argument_count() == [6, 7])) then
        call multiply(argument(2), parse_count(argument(3)), parse_scalar(argument(4)), argument(5), argument(6), &
                      parse_threads(7))
    else
        call fail("Usage: matmul_fortran build <B> <rows> <f16|bf16> <index> [threads]"//new_line("a")// &
                  "       matmul_fortran multiply <A> <rows> <f16|bf16> <index> <result> [threads]")
    end if

contains

    subroutine fail(message)
        character(len=*), intent(in) :: message
        write (error_unit, "(a)") message
        stop 1, quiet=.true.
    end subroutine

    subroutine check(outcome)
        type(usearch_outcome_t), intent(in) :: outcome
        character(kind=c_char), pointer :: message(:)
        if (outcome%status == usearch_status_success_k) return
        call c_f_pointer(outcome%message, message, [strlen(outcome%message)])
        write (error_unit, "(*(a))") message
        stop 1, quiet=.true.
    end subroutine

    function argument(position) result(text)
        integer, intent(in) :: position
        character(len=:), allocatable :: text
        integer :: length
        call get_command_argument(position, length=length)
        allocate (character(len=length) :: text)
        call get_command_argument(position, text)
    end function

    integer function parse_count(text) result(count)
        character(len=*), intent(in) :: text
        integer :: status
        read (text, "(i32)", iostat=status) count
        if (status /= 0) count = 0
        if (count <= 0) call fail("Rows and threads must be positive numbers")
    end function

    !> Reads an optional argument, where zero lets USearch choose.
    integer function parse_threads(position) result(threads)
        integer, intent(in) :: position
        threads = 0
        if (command_argument_count() >= position) threads = parse_count(argument(position))
    end function

    real(real64) function now() result(seconds)
        integer(int64) :: ticks, ticks_per_second
        call system_clock(ticks, ticks_per_second)
        seconds = real(ticks, real64) / ticks_per_second
    end function

    integer(c_int) function parse_scalar(name) result(scalar)
        character(len=*), intent(in) :: name
        scalar = 0
        if (name == "f16") scalar = usearch_scalar_f16_k
        if (name == "bf16") scalar = usearch_scalar_bf16_k
        if (scalar == 0) call fail("Matrices must hold f16 or bf16 numbers")
    end function

    !> Opens a matrix, leaving the file at its first row.
    subroutine open_matrix(path, rows, unit, columns)
        character(len=*), intent(in) :: path
        integer, intent(in) :: rows
        integer, intent(out) :: unit, columns
        integer(int32) :: shape(2)
        integer :: status
        open (newunit=unit, file=path, access="stream", form="unformatted", action="read", status="old", iostat=status)
        if (status == 0) read (unit, iostat=status) shape
        if (status /= 0) shape = 0
        if (shape(1) < rows) call fail("Can't read that many rows")
        columns = shape(2)
    end subroutine

    !> Links some rows of B in memory, with row numbers as keys, refines the links, and saves the graph.
    subroutine build_part(unit, first_row, rows, columns, scalar, executor, path)
        integer, intent(in) :: unit, first_row, rows, columns
        integer(c_int), intent(in) :: scalar
        type(c_ptr), intent(in) :: executor
        character(len=*), intent(in), target :: path
        integer(int16), allocatable, target :: values(:, :)
        integer(int64), allocatable, target :: keys(:, :)
        type(usearch_outcome_t), target :: outcome
        type(c_ptr), target :: index
        integer :: done, count, row
        allocate (values(columns, rows_per_insertion_k))
        allocate (keys(2, rows_per_insertion_k), source=0_int64)
        call usearch_dense_init_ram(usearch_dense_init_ram_t( &
            index=c_loc(index), outcome=c_loc(outcome), metric=usearch_dense_metric_inner_k, &
            quantization=scalar, dimensions=columns))
        call check(outcome)
        call usearch_dense_reserve(usearch_dense_reserve_t( &
            index=index, executor=executor, outcome=c_loc(outcome), capacity=rows))
        call check(outcome)
        do done = 0, rows - 1, rows_per_insertion_k
            count = min(rows - done, rows_per_insertion_k)
            read (unit) values(:, :count)
            keys(1, :count) = [(first_row + done + row, row=0, count - 1)]
            call usearch_dense_insert(usearch_dense_insert_t( &
                index=index, executor=executor, outcome=c_loc(outcome), count=count, &
                keys=usearch_keys_view_t(c_loc(keys), 16), &
                vectors=usearch_rows_view_t(c_loc(values), 2 * columns, columns, scalar)))
            call check(outcome)
        end do
        call usearch_dense_refine(usearch_dense_refine_t(index=index, executor=executor, outcome=c_loc(outcome)))
        call check(outcome)
        call usearch_dense_save(usearch_dense_save_t( &
            index=index, executor=executor, outcome=c_loc(outcome), &
            path=usearch_bytes_view_t(c_loc(path), len(path))))
        call check(outcome)
        call usearch_dense_free(index)
    end subroutine build_part

    subroutine build(matrix_path, rows, scalar, index_path, threads)
        character(len=*), intent(in) :: matrix_path, index_path
        integer, intent(in) :: rows, threads
        integer(c_int), intent(in) :: scalar
        type(usearch_outcome_t), target :: outcome
        type(c_ptr), target :: executor
        character(len=:), allocatable, target :: part_path
        character(len=12) :: part
        integer :: matrix, manifest, columns, first_row, count
        integer(int64) :: bytes
        real(real64) :: started
        call open_matrix(matrix_path, rows, matrix, columns)
        call usearch_executor_for_ram(usearch_executor_for_ram_t( &
            executor=c_loc(executor), outcome=c_loc(outcome), threads=threads))
        call check(outcome)

        ! The manifest names the files of all parts, relative to its own folder
        open (newunit=manifest, file=index_path, access="stream", form="formatted", action="write", status="replace")
        write (manifest, "(a)", advance="no") '{"files":['
        started = now()
        do first_row = 0, rows - 1, rows_per_part_k
            count = min(rows - first_row, rows_per_part_k)
            write (part, "(i0)") first_row / rows_per_part_k
            part_path = index_path//"."//trim(part)//".safegraphs"
            call build_part(matrix, first_row, count, columns, scalar, executor, part_path)
            inquire (file=part_path, size=bytes)
            if (first_row > 0) write (manifest, "(a)", advance="no") ","
            write (manifest, "(3a, i0, a, i0, a)", advance="no") '{"path":"', &
                part_path(index(part_path, "/", back=.true.) + 1:), '","bytes":', bytes, ',"nodes":', count, "}"
            print '("Linked ", i0, " of ", i0, " rows after ", i0, " s")', first_row + count, rows, &
                nint(now() - started)
        end do
        write (manifest, "(a)") "]}"
        close (manifest)
        close (matrix)
        call usearch_executor_free(executor)
    end subroutine build

    !> Saves C as compressed sparse rows, with 4 bytes for the column of an entry and 4 for its value.
    subroutine write_product(path, c, rows, columns)
        character(len=*), intent(in) :: path
        type(usearch_matches_tape_view_t), intent(in) :: c
        integer, intent(in) :: rows
        integer(c_size_t), intent(in) :: columns
        integer(c_size_t), pointer :: offsets(:)
        integer(int32), pointer :: keys(:, :)
        real(real64), pointer :: products(:)
        integer :: output
        call c_f_pointer(c%offsets, offsets, [rows + 1])
        ! A key takes 16 bytes, and starts with the number of a row
        call c_f_pointer(c%keys, keys, [4_c_size_t, offsets(rows + 1)])
        call c_f_pointer(c%scores, products, [offsets(rows + 1)])
        open (newunit=output, file=path, access="stream", form="unformatted", action="write", status="replace")
        write (output) int(rows, int64), int(columns, int64), offsets(rows + 1), offsets, keys(1, :), &
            real(products, real32)
        close (output)
    end subroutine write_product

    subroutine multiply(matrix_path, rows, scalar, index_path, result_path, threads)
        character(len=*), intent(in) :: matrix_path, result_path
        character(len=*), intent(in), target :: index_path
        integer, intent(in) :: rows, threads
        integer(c_int), intent(in) :: scalar
        integer(int16), allocatable, target :: a(:, :)
        type(usearch_outcome_t), target :: outcome
        type(usearch_matches_tape_view_t), target :: c
        type(usearch_dense_index_description_t), target :: b
        type(c_ptr), target :: executor, index, arena
        integer(c_size_t), pointer :: offsets(:)
        integer :: matrix, columns
        call open_matrix(matrix_path, rows, matrix, columns)
        allocate (a(columns, rows))
        read (matrix) a
        close (matrix)

        call usearch_executor_for_nvme(usearch_executor_for_nvme_t( &
            executor=c_loc(executor), outcome=c_loc(outcome), threads=threads))
        call check(outcome)
        call usearch_dense_view_nvme(usearch_dense_view_nvme_t( &
            index=c_loc(index), executor=executor, outcome=c_loc(outcome), &
            path=usearch_bytes_view_t(c_loc(index_path), len(index_path)), key_table_limit=max_key_table_bytes_k))
        call check(outcome)
        call usearch_arena_init(usearch_arena_init_t(c_loc(arena), executor, c_loc(outcome)))
        call check(outcome)

        call usearch_dense_multiply(usearch_dense_multiply_t( &
            index=index, executor=executor, outcome=c_loc(outcome), count=rows, &
            left=usearch_rows_view_t(c_loc(a), 2 * columns, columns, scalar), products=c_loc(c), arena=arena, &
            expansion_factor=graph_expansion_k))
        call check(outcome)
        call usearch_dense_describe(usearch_dense_describe_t( &
            index=index, executor=executor, outcome=c_loc(outcome), description=c_loc(b)))
        call check(outcome)
        call c_f_pointer(c%offsets, offsets, [rows + 1])
        print '("Computed ", i0, " entries of C per row of A")', nint(real(offsets(rows + 1), real64) / rows)
        call write_product(result_path, c, rows, b%size)
        call usearch_arena_free(arena)
        call usearch_dense_free(index)
        call usearch_executor_free(executor)
    end subroutine multiply
end program matmul_from_ssd
