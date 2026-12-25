!> The part of USearch's C interface that external-memory products need.
!> Every component has a default, so a constructor names only the arguments it sets, like C's designators.
!>
!> File: sparse-matmul/usearch.f90
!> Author: Ash Vardanian
!> Date: December 24, 2026
module usearch
    use, intrinsic :: iso_c_binding, only: c_funptr, c_int, c_null_funptr, c_null_ptr, c_ptr, c_size_t
    implicit none (type, external)
    public

    integer(c_int), parameter :: usearch_status_success_k = 0
    integer(c_int), parameter :: usearch_scalar_bf16_k = 3, usearch_scalar_f16_k = 4
    integer(c_int), parameter :: usearch_dense_metric_inner_k = 1
    integer(c_int), parameter :: usearch_mood_parked_k = 0

    type, bind(C) :: usearch_outcome_t
        integer(c_int) :: status = 0
        type(c_ptr) :: message = c_null_ptr
    end type

    type, bind(C) :: usearch_bytes_view_t
        type(c_ptr) :: data = c_null_ptr
        integer(c_size_t) :: length = 0
    end type

    type, bind(C) :: usearch_keys_view_t
        type(c_ptr) :: data = c_null_ptr
        integer(c_size_t) :: stride = 0
    end type

    type, bind(C) :: usearch_rows_view_t
        type(c_ptr) :: data = c_null_ptr
        integer(c_size_t) :: stride = 0
        integer(c_size_t) :: columns = 0
        integer(c_int) :: scalar = 0
    end type

    type, bind(C) :: usearch_matches_tape_view_t
        type(c_ptr) :: keys = c_null_ptr
        type(c_ptr) :: scores = c_null_ptr
        type(c_ptr) :: offsets = c_null_ptr
    end type

    type, bind(C) :: usearch_ram_options_t
        type(c_ptr) :: memory_domains = c_null_ptr
        integer(c_size_t) :: memory_domains_count = 0
    end type

    type, bind(C) :: usearch_nvme_options_t
        type(c_ptr) :: paths = c_null_ptr
        integer(c_size_t) :: paths_count = 0
    end type

    type, bind(C) :: usearch_progress_t
        type(c_funptr) :: callback = c_null_funptr
        type(c_ptr) :: state = c_null_ptr
        integer(c_size_t) :: steps = 0
    end type

    type, bind(C) :: usearch_predicate_t
        type(c_funptr) :: callback = c_null_funptr
        type(c_ptr) :: state = c_null_ptr
        integer(c_int) :: cost = 0
    end type

    type, bind(C) :: usearch_executor_for_ram_t
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        type(usearch_ram_options_t) :: ram = usearch_ram_options_t()
        integer(c_int) :: cpu_class_ceiling = 0
        integer(c_size_t) :: threads = 0
        integer(c_size_t) :: scratch_limit = 0
    end type

    type, bind(C) :: usearch_executor_for_nvme_t
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        type(usearch_nvme_options_t) :: nvme = usearch_nvme_options_t()
        type(usearch_ram_options_t) :: ram = usearch_ram_options_t()
        integer(c_int) :: cpu_class_ceiling = 0
        integer(c_size_t) :: threads = 0
        integer(c_int) :: nvme_class = 0
        integer(c_size_t) :: scratch_limit = 0
    end type

    type, bind(C) :: usearch_arena_init_t
        type(c_ptr) :: arena = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
    end type

    type, bind(C) :: usearch_dense_init_ram_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: metric = 0
        integer(c_int) :: quantization = 0
        integer(c_size_t) :: dimensions = 0
        integer(c_size_t) :: connectivity = 0
        integer(c_size_t) :: values_per_key = 0
        type(usearch_ram_options_t) :: ram = usearch_ram_options_t()
        integer(c_int) :: cpu_class_ceiling = 0
        integer(c_size_t) :: shard_capacity = 0
        integer(c_size_t) :: memory_limit = 0
    end type

    type, bind(C) :: usearch_dense_insert_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: completion = 0
        integer(c_size_t) :: count = 0
        type(usearch_keys_view_t) :: keys = usearch_keys_view_t()
        type(usearch_rows_view_t) :: vectors = usearch_rows_view_t()
        integer(c_size_t) :: expansion_factor = 0
        type(usearch_progress_t) :: progress = usearch_progress_t()
        type(c_ptr) :: stats = c_null_ptr
    end type

    type, bind(C) :: usearch_refine_options_t
        integer(c_size_t) :: expansion_factor = 0
        integer(c_size_t) :: memory_limit = 0
    end type

    type, bind(C) :: usearch_dense_refine_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: completion = 0
        type(c_ptr) :: report = c_null_ptr
        type(usearch_refine_options_t) :: refine = usearch_refine_options_t()
        type(usearch_progress_t) :: progress = usearch_progress_t()
        type(c_ptr) :: stats = c_null_ptr
        type(c_ptr) :: plan = c_null_ptr
        type(c_ptr) :: phase = c_null_ptr
    end type

    type, bind(C) :: usearch_dense_save_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: completion = 0
        type(usearch_bytes_view_t) :: path = usearch_bytes_view_t()
        type(usearch_progress_t) :: progress = usearch_progress_t()
    end type

    type, bind(C) :: usearch_dense_view_nvme_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: completion = 0
        type(usearch_bytes_view_t) :: path = usearch_bytes_view_t()
        type(usearch_nvme_options_t) :: nvme = usearch_nvme_options_t()
        integer(c_int) :: cpu_class_ceiling = 0
        integer(c_size_t) :: key_table_limit = 0
    end type

    type, bind(C) :: usearch_dense_reserve_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: completion = 0
        integer(c_size_t) :: capacity = 0
    end type

    type, bind(C) :: usearch_dense_multiply_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: completion = 0
        integer(c_size_t) :: count = 0
        type(usearch_rows_view_t) :: left = usearch_rows_view_t()
        type(c_ptr) :: products = c_null_ptr
        type(c_ptr) :: written = c_null_ptr
        type(c_ptr) :: required = c_null_ptr
        type(c_ptr) :: arena = c_null_ptr
        integer(c_size_t) :: wanted = 0
        integer(c_size_t) :: expansion_factor = 0
        integer(c_int) :: traversal = 0
        type(usearch_predicate_t) :: predicate = usearch_predicate_t()
        type(usearch_progress_t) :: progress = usearch_progress_t()
        type(c_ptr) :: stats = c_null_ptr
    end type

    type, bind(C) :: usearch_dense_metadata_t
        integer(c_int) :: metric = 0
        integer(c_int) :: quantization = 0
        integer(c_size_t) :: dimensions = 0
        integer(c_size_t) :: connectivity = 0
    end type

    type, bind(C) :: usearch_dense_index_description_t
        type(usearch_dense_metadata_t) :: metadata = usearch_dense_metadata_t()
        integer(c_size_t) :: size = 0
        integer(c_size_t) :: capacity = 0
        integer(c_size_t) :: memory_usage = 0
        integer(c_int) :: cpu_class = 0
        integer(c_int) :: gpu_class = 0
        integer(c_size_t) :: shards_count = 0
        integer(c_int) :: load_path = 0
    end type

    type, bind(C) :: usearch_dense_describe_t
        type(c_ptr) :: index = c_null_ptr
        type(c_ptr) :: executor = c_null_ptr
        type(c_ptr) :: outcome = c_null_ptr
        integer(c_int) :: completion = 0
        type(c_ptr) :: description = c_null_ptr
    end type

    ! No `intent(in)`: the library writes through the pointers inside, and gfortran would assume it doesn't.
    interface
        subroutine usearch_executor_for_ram(arguments) bind(C)
            import :: usearch_executor_for_ram_t
            type(usearch_executor_for_ram_t) :: arguments
        end subroutine
        subroutine usearch_executor_for_nvme(arguments) bind(C)
            import :: usearch_executor_for_nvme_t
            type(usearch_executor_for_nvme_t) :: arguments
        end subroutine
        subroutine usearch_executor_free(executor) bind(C)
            import :: c_ptr
            type(c_ptr), value :: executor
        end subroutine
        subroutine usearch_arena_init(arguments) bind(C)
            import :: usearch_arena_init_t
            type(usearch_arena_init_t) :: arguments
        end subroutine
        subroutine usearch_arena_free(arena) bind(C)
            import :: c_ptr
            type(c_ptr), value :: arena
        end subroutine
        subroutine usearch_dense_init_ram(arguments) bind(C)
            import :: usearch_dense_init_ram_t
            type(usearch_dense_init_ram_t) :: arguments
        end subroutine
        subroutine usearch_dense_insert(arguments) bind(C)
            import :: usearch_dense_insert_t
            type(usearch_dense_insert_t) :: arguments
        end subroutine
        subroutine usearch_dense_refine(arguments) bind(C)
            import :: usearch_dense_refine_t
            type(usearch_dense_refine_t) :: arguments
        end subroutine
        subroutine usearch_dense_save(arguments) bind(C)
            import :: usearch_dense_save_t
            type(usearch_dense_save_t) :: arguments
        end subroutine
        subroutine usearch_dense_view_nvme(arguments) bind(C)
            import :: usearch_dense_view_nvme_t
            type(usearch_dense_view_nvme_t) :: arguments
        end subroutine
        subroutine usearch_dense_reserve(arguments) bind(C)
            import :: usearch_dense_reserve_t
            type(usearch_dense_reserve_t) :: arguments
        end subroutine
        subroutine usearch_dense_multiply(arguments) bind(C)
            import :: usearch_dense_multiply_t
            type(usearch_dense_multiply_t) :: arguments
        end subroutine
        subroutine usearch_dense_describe(arguments) bind(C)
            import :: usearch_dense_describe_t
            type(usearch_dense_describe_t) :: arguments
        end subroutine
        subroutine usearch_dense_free(index) bind(C)
            import :: c_ptr
            type(c_ptr), value :: index
        end subroutine
        !> From the C standard library, for the length of messages.
        integer(c_size_t) function strlen(text) bind(C)
            import :: c_ptr, c_size_t
            type(c_ptr), value :: text
        end function
    end interface
end module usearch
