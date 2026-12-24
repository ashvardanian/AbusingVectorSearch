!> Computes softmax(s * A @ B.T) @ B for a matrix B on an SSD, reading only the rows that matter.
!>
!> C = A @ B.T is far larger than A and B, but few of its entries matter to the softmax. USearch
!> walks a graph on the SSD towards the largest ones, and returns C as a sparse matrix.
!>
!> - `build` links the rows of B into graphs, one after another, each small enough for memory.
!> - `multiply` finds the large entries of C, and averages the rows of B they belong to.
!>
!> Matrices start with two 32-bit counts, of rows and columns, and hold `f16` or `bf16` numbers,
!> which travel as 16-bit integers. The result has the same layout and holds `f32` numbers. Fortran
!> stores columns together, so row `i` of B is `b(:, i)`.
!>
!> Both use as many threads as OpenMP allows, so set `OMP_NUM_THREADS` to leave some cores free.
!>
!>     cmake -B build_release && cmake --build build_release --target matmul_fortran
!>     build_release/matmul_fortran build base.10M.f16.bin 10000000 f16 base.10M.safegraphs.json
!>     build_release/matmul_fortran multiply query.10K.f16.bin 1000 f16 base.10M.safegraphs.json result.fbin
!>
!> File: sparse-matmul/matmul.f90
!> Author: Ash Vardanian
!> Date: December 24, 2026
program matmul_from_ssd
    use, intrinsic :: iso_c_binding, only: c_char, c_f_pointer, c_int, c_loc, c_ptr, c_size_t
    use, intrinsic :: iso_fortran_env, only: int16, int32, int64, real32, real64, error_unit
    use omp_lib
    use usearch
    implicit none (type, external)

    !> Rows of B linked into one graph, which takes 12.8 GB of memory for 200 columns.
    integer, parameter :: rows_per_part_k = 10000000

    !> Rows of B read from its file at once, as the graph keeps a copy of its own.
    integer, parameter :: rows_per_insertion_k = 100000

    !> Limits the table that finds rows of B by their numbers, with about 11 bytes for each.
    integer(c_size_t), parameter :: max_key_table_bytes_k = 4_c_size_t * 2_c_size_t**30

    !> Candidates a walk keeps in sight, as more make it slower and more accurate.
    integer(c_size_t), parameter :: graph_expansion_k = 256

    !> Scales C before the softmax, called `s` above, as larger ones favor the most similar rows.
    real(real64), parameter :: softmax_sharpness_k = 100

    !> Rows of B that weigh less than this share of the heaviest one are skipped.
    real(real64), parameter :: min_relative_weight_k = 1e-6_real64

    if (argument(1) == "build" .and. command_argument_count() == 5) then
        call build(argument(2), parse_rows(argument(3)), parse_scalar(argument(4)), argument(5))
    else if (argument(1) == "multiply" .and. command_argument_count() == 6) then
        call multiply(argument(2), parse_rows(argument(3)), parse_scalar(argument(4)), argument(5), argument(6))
    else
        call fail("Usage: matmul_fortran build <B> <rows> <f16|bf16> <index>"//new_line("a")// &
                  "       matmul_fortran multiply <A> <rows> <f16|bf16> <index> <result>")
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

    integer function parse_rows(text) result(rows)
        character(len=*), intent(in) :: text
        integer :: status
        read (text, "(i32)", iostat=status) rows
        if (status /= 0) rows = 0
        if (rows <= 0) call fail("The number of rows must be a positive number")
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
        character(len=256) :: reason
        open (newunit=unit, file=path, access="stream", form="unformatted", action="read", status="old", &
              iostat=status, iomsg=reason)
        if (status == 0) read (unit, iostat=status, iomsg=reason) shape
        if (status /= 0) call fail("Can't read "//path//": "//trim(reason))
        if (shape(1) < rows) call fail(path//" has fewer rows")
        columns = shape(2)
    end subroutine

    !> Links some rows of B in memory, with row numbers as keys, and saves the graph.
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
        call usearch_dense_save(usearch_dense_save_t( &
            index=index, executor=executor, outcome=c_loc(outcome), &
            path=usearch_bytes_view_t(c_loc(path), len(path))))
        call check(outcome)
        call usearch_dense_free(index)
    end subroutine build_part

    subroutine build(matrix_path, rows, scalar, index_path)
        character(len=*), intent(in) :: matrix_path, index_path
        integer, intent(in) :: rows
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
            executor=c_loc(executor), outcome=c_loc(outcome), threads=omp_get_max_threads()))
        call check(outcome)

        ! The manifest names the files of all parts, relative to its own folder
        open (newunit=manifest, file=index_path, access="stream", form="formatted", action="write", status="replace")
        write (manifest, "(a)", advance="no") '{"files":['
        started = omp_get_wtime()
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
                nint(omp_get_wtime() - started)
        end do
        write (manifest, "(a)") "]}"
        close (manifest)
        close (matrix)
        call usearch_executor_free(executor)
    end subroutine build

    !> Averages the rows of B by the softmax of one row of C, and counts the rows it reads.
    subroutine average_rows(index, arena, keys, products, average, rows_read)
        type(c_ptr), intent(in) :: index, arena
        type(usearch_key_t), intent(in) :: keys(:)
        real(real64), intent(in) :: products(:)
        real(real32), intent(out) :: average(:)
        integer(int64), intent(inout) :: rows_read
        type(usearch_outcome_t), target :: outcome
        type(usearch_rows_view_t), target :: row
        real(real32), pointer :: values(:)
        real(real64) :: sums(size(average)), weight, total, largest
        integer :: entry
        sums = 0
        total = 0
        largest = maxval(products)
        do entry = 1, size(products)
            weight = exp(softmax_sharpness_k * (products(entry) - largest))
            if (weight < min_relative_weight_k) cycle
            call usearch_dense_get(usearch_dense_get_t( &
                index=index, outcome=c_loc(outcome), key=keys(entry), &
                vectors=c_loc(row), arena=arena, outputs_scalar=usearch_scalar_f32_k))
            call check(outcome)
            call c_f_pointer(row%data, values, [size(average)])
            sums = sums + weight * values
            total = total + weight
            rows_read = rows_read + 1
        end do
        average = real(sums / total, real32)
    end subroutine average_rows

    subroutine multiply(matrix_path, rows, scalar, index_path, result_path)
        character(len=*), intent(in) :: matrix_path, result_path
        character(len=*), intent(in), target :: index_path
        integer, intent(in) :: rows
        integer(c_int), intent(in) :: scalar
        integer(int16), allocatable, target :: a(:, :)
        real(real32), allocatable :: averages(:, :)
        type(usearch_outcome_t), target :: outcome
        type(usearch_matches_tape_view_t), target :: c
        type(c_ptr), target :: executor, index, arena, thread_arena
        type(usearch_key_t), pointer :: keys(:)
        real(real64), pointer :: products(:)
        integer(c_size_t), pointer :: offsets(:)
        integer(int64) :: rows_read
        integer :: matrix, output, columns, row
        real(real64) :: started, opened, multiplied, averaged
        call open_matrix(matrix_path, rows, matrix, columns)
        allocate (a(columns, rows))
        read (matrix) a
        close (matrix)

        call usearch_executor_for_nvme(usearch_executor_for_nvme_t( &
            executor=c_loc(executor), outcome=c_loc(outcome), threads=omp_get_max_threads()))
        call check(outcome)
        started = omp_get_wtime()
        call usearch_dense_view_nvme(usearch_dense_view_nvme_t( &
            index=c_loc(index), executor=executor, outcome=c_loc(outcome), &
            path=usearch_bytes_view_t(c_loc(index_path), len(index_path)), key_table_limit=max_key_table_bytes_k))
        call check(outcome)
        call usearch_arena_init(usearch_arena_init_t(c_loc(arena), executor, c_loc(outcome)))
        call check(outcome)

        opened = omp_get_wtime()
        call usearch_dense_multiply(usearch_dense_multiply_t( &
            index=index, executor=executor, outcome=c_loc(outcome), count=rows, &
            left=usearch_rows_view_t(c_loc(a), 2 * columns, columns, scalar), products=c_loc(c), arena=arena, &
            expansion_factor=graph_expansion_k))
        call check(outcome)
        call c_f_pointer(c%offsets, offsets, [rows + 1])
        call c_f_pointer(c%keys, keys, [offsets(rows + 1)])
        call c_f_pointer(c%scores, products, [offsets(rows + 1)])
        multiplied = omp_get_wtime()

        ! The threads of USearch would spin until its next call, while the averages need the cores
        call usearch_executor_drain(usearch_executor_drain_t(executor, c_loc(outcome), usearch_mood_parked_k))
        call check(outcome)

        ! Without an executor every thread reads rows on its own, so the SSD serves many at once
        allocate (averages(columns, rows))
        rows_read = 0
        !$omp parallel private(outcome, thread_arena) reduction(+:rows_read)
        call usearch_arena_init(usearch_arena_init_t(arena=c_loc(thread_arena), outcome=c_loc(outcome)))
        call check(outcome)
        !$omp do schedule(dynamic)
        do row = 1, rows
            call average_rows(index, thread_arena, keys(offsets(row) + 1:offsets(row + 1)), &
                              products(offsets(row) + 1:offsets(row + 1)), averages(:, row), rows_read)
        end do
        !$omp end do
        call usearch_arena_free(thread_arena)
        !$omp end parallel
        averaged = omp_get_wtime()

        print '("Opened B in ", i0, " ms")', nint((opened - started) * 1000)
        print '("Found ", i0, " entries of C per row of A, at ", i0, " rows/s")', &
            nint(real(offsets(rows + 1), real64) / rows), nint(rows / (multiplied - opened))
        print '("Averaged ", i0, " rows of B per row of A, at ", i0, " rows/s")', &
            nint(real(rows_read, real64) / rows), nint(rows / (averaged - multiplied))

        open (newunit=output, file=result_path, access="stream", form="unformatted", action="write", status="replace")
        write (output) int([rows, columns], int32), averages
        close (output)
        call usearch_arena_free(arena)
        call usearch_dense_free(index)
        call usearch_executor_free(executor)
    end subroutine multiply
end program matmul_from_ssd
