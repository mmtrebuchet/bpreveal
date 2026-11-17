! libushuffle.f90 - k-let-preserving sequence shuffles (the uShuffle algorithm) for BPReveal.
!
! Written with an AI tool (Claude Code, Claude Opus 5.5, 2026-11-17) for Charles McAnany as a Fortran
! replacement for libushuffle.c, which was the uShuffle C library by Jiang et al.
! with BPReveal glue code added. The algorithm is uShuffle's; this file is a rewrite and
! shares no code with the original. Two things changed on purpose:
!
!   * Bug fix. The C code handled sequences with the C string functions strncpy and strncmp.
!     These treat the byte 0 as end-of-string. shuffleOhe packs an all-zero one-hot row
!     (an N) into the byte 0, so sequences with N were corrupted. At k = 1 every base after
!     the first N became N. At larger k, different (k-1)-lets were merged and k-let counts
!     were not preserved. Here (k-1)-lets are compared as fixed-length arrays, so every byte
!     value, 0 included, is an ordinary letter.
!   * No global state. The C code kept its graph and its RNG (libc random()) in globals, so
!     the Python wrapper needed a lock. Here, every call builds its own graph and its own
!     random number generator, seeded from the `seed` argument. The entry points are marked
!     f2py threadsafe, so they release the GIL, and threads can shuffle in parallel.
!     Consequence: shuffles are NOT bit-identical to the old C library for the same seed.
!
! Build (the Python module name must be libushuffle; no .pyf file is needed):
!     f2py -c libushuffle.f90 -m libushuffle
!
! Python interface. f2py lowercases names. Arrays are in Fortran (column-major) order. The
! wrapper in bpreveal/ushuffle.py passes transposes so that no data is copied:
!     out = shufflestr(input, kmersize, numshuffles, seed)
!         input: int8 (length,)   ->  out: int8 (length, numshuffles)
!     out = shuffleohe(input, kmersize, numshuffles, seed)
!         input: int8 (alphabetsize, length), alphabetsize <= 8
!                                 ->  out: int8 (alphabetsize, length, numshuffles)
!     draws = xoshirodraws(state, n)
!         state: int64 (4,), n: int  ->  draws: int64 (n,).  Test hook for the RNG only.
!
! The algorithm (Jiang M, Anderson J, Gillespie J, Mayne M. uShuffle: a useful tool for
! shuffling biological sequences while preserving the k-let counts. BMC Bioinformatics
! 2008;9:192. https://doi.org/10.1186/1471-2105-9-192):
!   The (k-1)-lets of the sequence are the vertices of a directed multigraph, and each of the
!   L-k+1 overlapping k-lets is an edge from its prefix (k-1)-let to its suffix (k-1)-let.
!   The input sequence is one Eulerian trail through this graph. It starts at the first
!   (k-1)-let and ends at the last one. Every sequence with the same k-let counts and the
!   same first (k-1)-let is another such trail. A uniformly random trail is drawn in three
!   steps. (1) Use Wilson's algorithm to draw a uniformly random arborescence (spanning tree)
!   of "last exit" edges pointing toward the final vertex. (2) For each vertex, put its
!   tree edge last and randomly permute its other out-edges. (3) Walk from the first vertex,
!   always taking the next unused out-edge.
!   Special cases: k <= 1 is a plain random permutation; k >= L returns the input unchanged.
!
! This file follows the structure of the uShuffle C code, so their notice is kept verbatim:
!
! Copyright (c) 2007
!   Minghui Jiang, James Anderson, Joel Gillespie, and Martin Mayne.
! All rights reserved.
!
! Redistribution and use in source and binary forms, with or without
! modification, are permitted provided that the following conditions are met:
! 1. Redistributions of source code must retain the above copyright notice,
!      this list of conditions and the following disclaimer.
! 2. Redistributions in binary form must reproduce the above copyright notice,
!      this list of conditions and the following disclaimer in the
!      documentation and/or other materials provided with the distribution.
! 3. The names of its contributors may not be used to endorse or promote
!      products derived from this software without specific prior written
!      permission.
!
! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
! "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
! TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
! PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
! CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
! EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
! PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
! PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
! LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
! NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
! SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

module ushuffle_core
    ! Everything except the f2py entry points (which are at the bottom of the file, outside
    ! this module, so that f2py exposes them at the top level of the Python module).
    use iso_c_binding, only: c_int8_t, c_int64_t
    implicit none
    private
    public :: rng_t, rng_seed, rng_next, shuffle_symbols

    ! xoshiro128** works on unsigned 32-bit words. Fortran has no unsigned integers, and
    ! signed overflow is not allowed by the standard. So every 32-bit word is stored in the
    ! low 32 bits of a 64-bit integer, and every result is masked back to 32 bits. No
    ! intermediate value ever exceeds 2**49, so all arithmetic stays in range without
    ! relying on wrap-around.
    integer(c_int64_t), parameter :: MASK32 = 4294967295_c_int64_t   ! 2**32 - 1
    integer(c_int64_t), parameter :: TWO32 = 4294967296_c_int64_t    ! 2**32
    integer(c_int64_t), parameter :: MASK16 = 65535_c_int64_t
    integer(c_int64_t), parameter :: GOLDEN32 = 2654435769_c_int64_t ! 0x9E3779B9

    type :: rng_t
        ! xoshiro128** state: four 32-bit words. It must not be all zero.
        ! s(1:4) corresponds to s[0..3] in the reference C code.
        integer(c_int64_t) :: s(4) = 0
    end type rng_t

    type :: let_graph
        ! The de Bruijn-style multigraph of one input sequence. "Let" means (k-1)-let.
        ! Vertices are numbered 1..nVertices in the order of first appearance, so vertex 1
        ! is always the first let of the sequence.
        integer :: nVertices = 0
        integer :: root = 0                     ! vertex of the last let; the walk ends there
        integer, allocatable :: vertexPos(:)    ! (nVertices) start of the first copy of
                                                !   each let in the sequence
        integer, allocatable :: edgeStart(:)    ! (nVertices + 1) CSR offsets: the out-edges
                                                !   of vertex v are edgeTarget(edgeStart(v) :
                                                !   edgeStart(v+1) - 1)
        integer, allocatable :: edgeTarget(:)   ! (L - k + 1) target vertex of each edge
    end type let_graph

    interface permute
        module procedure permute_int, permute_int8
    end interface permute

contains

    ! ---------------------------------------------------------------------------------------
    ! Random numbers: xoshiro128** (Blackman & Vigna, https://prng.di.unimi.it/), seeded
    ! with a splitmix-style sequence of MurmurHash3 finalizers. Unsigned arithmetic is done
    ! modulo 2**32 in 64-bit integers (see MASK32 above).
    ! ---------------------------------------------------------------------------------------

    pure function mul32(a, b) result(p)
        ! (a * b) mod 2**32 for a, b in [0, 2**32). b is split into 16-bit halves so that
        ! no product exceeds 2**48.
        integer(c_int64_t), intent(in) :: a, b
        integer(c_int64_t) :: p
        p = iand(a * iand(b, MASK16) + ishft(iand(a * ishft(b, -16), MASK16), 16), MASK32)
    end function mul32

    pure function rotl32(x, r) result(y)
        ! 32-bit left rotation by r (0 < r < 32) of x in [0, 2**32).
        integer(c_int64_t), intent(in) :: x
        integer, intent(in) :: r
        integer(c_int64_t) :: y
        y = iand(ior(ishft(x, r), ishft(x, r - 32)), MASK32)
    end function rotl32

    pure function fmix32(x) result(h)
        ! MurmurHash3's 32-bit finalizer: a bijection on [0, 2**32) with good avalanche.
        integer(c_int64_t), intent(in) :: x
        integer(c_int64_t) :: h
        h = ieor(x, ishft(x, -16))
        h = mul32(h, 2246822507_c_int64_t)    ! 0x85EBCA6B
        h = ieor(h, ishft(h, -13))
        h = mul32(h, 3266489909_c_int64_t)    ! 0xC2B2AE35
        h = ieor(h, ishft(h, -16))
    end function fmix32

    pure subroutine rng_seed(rng, seed)
        ! Set rng's state from any 64-bit seed. Both halves of the seed matter. The four
        ! state words are hashes of a counter that steps by the golden ratio, which is the
        ! seeding scheme the xoshiro authors recommend (with splitmix64), cut down to 32 bits.
        type(rng_t), intent(out) :: rng
        integer(c_int64_t), intent(in) :: seed
        integer(c_int64_t) :: counter
        integer :: i
        ! ishft is a logical shift, so a negative seed gives a well-defined high half.
        counter = ieor(iand(seed, MASK32), fmix32(iand(ishft(seed, -32), MASK32)))
        do i = 1, 4
            counter = iand(counter + GOLDEN32, MASK32)
            rng%s(i) = fmix32(counter)
        end do
        if (all(rng%s == 0)) rng%s(1) = 1   ! can't happen in practice, but the all-zero
                                            ! state is a fixed point of the generator
    end subroutine rng_seed

    function rng_next(rng) result(r)
        ! Next 32-bit output in [0, 2**32), returned in a 64-bit integer.
        ! A line-by-line translation of next() in xoshiro128starstar.c.
        type(rng_t), intent(inout) :: rng
        integer(c_int64_t) :: r, t
        r = mul32(rotl32(mul32(rng%s(2), 5_c_int64_t), 7), 9_c_int64_t)
        t = iand(ishft(rng%s(2), 9), MASK32)
        rng%s(3) = ieor(rng%s(3), rng%s(1))
        rng%s(4) = ieor(rng%s(4), rng%s(2))
        rng%s(2) = ieor(rng%s(2), rng%s(3))
        rng%s(1) = ieor(rng%s(1), rng%s(4))
        rng%s(3) = ieor(rng%s(3), t)
        rng%s(4) = rotl32(rng%s(4), 11)
    end function rng_next

    function rng_below(rng, n) result(j)
        ! Uniform integer in [0, n), for 1 <= n <= huge(n). Rejection sampling: draws that
        ! fall in the last, incomplete block of n values are discarded, so there is no
        ! modulo bias. (The C code used random() % n, which is slightly biased.)
        type(rng_t), intent(inout) :: rng
        integer, intent(in) :: n
        integer :: j
        integer(c_int64_t) :: r, limit
        limit = TWO32 - mod(TWO32, int(n, c_int64_t))    ! largest multiple of n <= 2**32
        do
            r = rng_next(rng)
            if (r < limit) exit
        end do
        j = int(mod(r, int(n, c_int64_t)))
    end function rng_below

    subroutine permute_int(a, rng)
        ! Uniform random permutation of a, in place (Fisher-Yates).
        integer, intent(inout) :: a(:)
        type(rng_t), intent(inout) :: rng
        integer :: i, j, tmp
        do i = size(a), 2, -1
            j = 1 + rng_below(rng, i)
            tmp = a(i); a(i) = a(j); a(j) = tmp
        end do
    end subroutine permute_int

    subroutine permute_int8(a, rng)
        ! As permute_int, for byte arrays.
        integer(c_int8_t), intent(inout) :: a(:)
        type(rng_t), intent(inout) :: rng
        integer :: i, j
        integer(c_int8_t) :: tmp
        do i = size(a), 2, -1
            j = 1 + rng_below(rng, i)
            tmp = a(i); a(i) = a(j); a(j) = tmp
        end do
    end subroutine permute_int8

    ! ---------------------------------------------------------------------------------------
    ! The shuffle.
    ! ---------------------------------------------------------------------------------------

    subroutine shuffle_symbols(seq, k, seed, out)
        ! Write size(out, 2) independent k-let-preserving shuffles of seq into the columns
        ! of out.
        !   seq:  (L) symbols. Any byte value is a letter, including 0.
        !   k:    k-let size. k <= 1 gives a plain permutation; k >= L copies seq.
        !   seed: RNG seed. The same seed, seq and k always give the same out.
        !   out:  (L, numShuffles)
        ! For k >= 2, every column has exactly the k-let counts of seq, starts with seq's
        ! first k-1 symbols, and ends with its last k-1. It is a uniform draw from all such
        ! sequences.
        integer(c_int8_t), intent(in) :: seq(:)
        integer, intent(in) :: k
        integer(c_int64_t), intent(in) :: seed
        integer(c_int8_t), intent(out) :: out(:, :)
        type(rng_t) :: rng
        type(let_graph) :: graph
        integer :: s

        call rng_seed(rng, seed)
        if (k >= size(seq)) then
            do s = 1, size(out, 2)
                out(:, s) = seq
            end do
        else if (k <= 1) then
            do s = 1, size(out, 2)
                out(:, s) = seq
                call permute(out(:, s), rng)
            end do
        else
            call build_graph(seq, k, graph)
            do s = 1, size(out, 2)
                call euler_walk(graph, seq, k, rng, out(:, s))
            end do
        end if
        ! graph's allocatable components are freed automatically on return.
    end subroutine shuffle_symbols

    subroutine build_graph(seq, k, graph)
        ! Build the (k-1)-let multigraph of seq, for 2 <= k < size(seq).
        ! Distinct lets are found with an open-addressing hash table. Two lets are the same
        ! vertex exactly when all k-1 of their symbols are equal; this comparison is what
        ! fixes the C code's NUL-byte bug.
        integer(c_int8_t), intent(in) :: seq(:)
        integer, intent(in) :: k
        type(let_graph), intent(out) :: graph
        integer, parameter :: HASH_PRIME = 2147483647    ! 2**31 - 1
        integer :: nLets, nEdges, tableSize, p, v, slot, i
        integer(c_int64_t) :: h
        integer, allocatable :: letVertex(:), table(:), fill(:)

        nLets = size(seq) - k + 2           ! positions where a (k-1)-let starts
        nEdges = nLets - 1                  ! = number of k-lets
        allocate(letVertex(nLets), graph%vertexPos(nLets))   ! vertexPos is trimmed later

        ! Hash table: power of two, at least twice the number of lets. 0 = empty slot.
        tableSize = 1
        do while (tableSize < 2 * nLets)
            tableSize = 2 * tableSize
        end do
        allocate(table(0:tableSize - 1))
        table = 0

        do p = 1, nLets
            ! Polynomial hash of the k-1 bytes (read as unsigned), kept below 2**31 by the
            ! mod so that h * 256 cannot overflow.
            h = 0
            do i = p, p + k - 2
                h = mod(h * 256 + iand(int(seq(i), c_int64_t), 255_c_int64_t), &
                        int(HASH_PRIME, c_int64_t))
            end do
            slot = int(iand(h, int(tableSize - 1, c_int64_t)))
            do    ! linear probing
                v = table(slot)
                if (v == 0) then    ! new let: make a vertex for it
                    graph%nVertices = graph%nVertices + 1
                    v = graph%nVertices
                    graph%vertexPos(v) = p
                    table(slot) = v
                    exit
                end if
                if (all(seq(graph%vertexPos(v):graph%vertexPos(v) + k - 2) == &
                        seq(p:p + k - 2))) exit    ! seen this let before
                slot = iand(slot + 1, tableSize - 1)
            end do
            letVertex(p) = v
        end do
        graph%vertexPos = graph%vertexPos(1:graph%nVertices)   ! trim (reallocates)
        graph%root = letVertex(nLets)

        ! Edge p goes from the let at p to the let at p + 1. Lay the edges out as compressed
        ! sparse rows grouped by source vertex: count out-degrees, take prefix sums, then fill.
        allocate(graph%edgeStart(graph%nVertices + 1), graph%edgeTarget(nEdges))
        graph%edgeStart = 0
        do p = 1, nEdges
            graph%edgeStart(letVertex(p) + 1) = graph%edgeStart(letVertex(p) + 1) + 1
        end do
        graph%edgeStart(1) = 1
        do v = 2, graph%nVertices + 1
            graph%edgeStart(v) = graph%edgeStart(v) + graph%edgeStart(v - 1)
        end do
        fill = graph%edgeStart(1:graph%nVertices)   ! next free slot for each source vertex
        do p = 1, nEdges
            graph%edgeTarget(fill(letVertex(p))) = letVertex(p + 1)
            fill(letVertex(p)) = fill(letVertex(p)) + 1
        end do
    end subroutine build_graph

    subroutine euler_walk(graph, seq, k, rng, out)
        ! Write one uniformly random Eulerian trail of graph, spelled as a sequence, into out.
        ! This permutes the out-edges in graph%edgeTarget in place. That is harmless: each
        ! call re-randomizes the order, and the multiset of edges never changes.
        type(let_graph), intent(inout) :: graph
        integer(c_int8_t), intent(in) :: seq(:)
        integer, intent(in) :: k
        type(rng_t), intent(inout) :: rng
        integer(c_int8_t), intent(out) :: out(:)
        ! Work arrays, (nVertices) each. Allocatable rather than automatic so that long
        ! sequences cannot overflow a thread's stack. They are freed on return.
        logical, allocatable :: inTree(:)
        integer, allocatable :: treeEdge(:)    ! index into edgeTarget of v's tree edge
        integer, allocatable :: cursor(:)      ! next unused out-edge of v during the walk
        integer :: u, v, first, last, pos, tmp

        allocate(inTree(graph%nVertices), treeEdge(graph%nVertices), cursor(graph%nVertices))
        associate (start => graph%edgeStart, edgeTo => graph%edgeTarget, root => graph%root)

            ! (1) Wilson's algorithm: random walks along out-edges from each vertex until
            ! they hit the tree. The most recent exit from each vertex wins (loop erasure),
            ! and then the path is added to the tree. Every vertex except root has at least
            ! one out-edge, because every let except possibly the last is followed by another.
            inTree = .false.
            inTree(root) = .true.
            do v = 1, graph%nVertices
                u = v
                do while (.not. inTree(u))
                    treeEdge(u) = start(u) + rng_below(rng, start(u + 1) - start(u))
                    u = edgeTo(treeEdge(u))
                end do
                u = v
                do while (.not. inTree(u))
                    inTree(u) = .true.
                    u = edgeTo(treeEdge(u))
                end do
            end do

            ! (2) The tree edge is the last exit from its vertex; the order of the other
            ! out-edges is uniformly random. Root has no tree edge.
            do v = 1, graph%nVertices
                first = start(v)
                last = start(v + 1) - 1
                if (v == root) then
                    call permute(edgeTo(first:last), rng)
                else
                    tmp = edgeTo(treeEdge(v))
                    edgeTo(treeEdge(v)) = edgeTo(last)
                    edgeTo(last) = tmp
                    call permute(edgeTo(first:last - 1), rng)
                end if
            end do

            ! (3) Walk from the first let (vertex 1). Each step adds the last symbol of the
            ! let it arrives at.
            out(1:k - 1) = seq(1:k - 1)
            cursor = start(1:graph%nVertices)
            u = 1
            pos = k
            do while (cursor(u) < start(u + 1))
                v = edgeTo(cursor(u))
                cursor(u) = cursor(u) + 1
                out(pos) = seq(graph%vertexPos(v) + k - 2)
                pos = pos + 1
                u = v
            end do
        end associate

        ! An Eulerian trail uses every edge, so the walk has written all of out. If it
        ! hasn't, out holds garbage and the bug must not pass silently.
        if (pos /= size(seq) + 1) error stop "libushuffle: Euler walk ended early (bug)"
    end subroutine euler_walk

end module ushuffle_core


! -------------------------------------------------------------------------------------------
! f2py entry points. These are outside the module so that they appear at the top level of
! the Python module. They use iso_c_binding kinds, which f2py maps to numpy dtypes.
! "!f2py threadsafe" makes the wrapper release the GIL during the call. That is safe because
! nothing here touches global state.
! -------------------------------------------------------------------------------------------

subroutine shuffleStr(input, length, kmerSize, numShuffles, seed, output)
    ! numShuffles k-let-preserving shuffles of a byte string. See shuffle_symbols.
    use iso_c_binding, only: c_int64_t
    use ushuffle_core, only: shuffle_symbols
    implicit none
    !f2py threadsafe
    integer, intent(in) :: length
    integer(kind=1), intent(in) :: input(length)
    integer, intent(in) :: kmerSize
    integer, intent(in) :: numShuffles
    !f2py check(numShuffles >= 0) numShuffles
    integer(c_int64_t), intent(in) :: seed
    integer(kind=1), intent(out) :: output(length, numShuffles)
    call shuffle_symbols(input, kmerSize, seed, output)
end subroutine shuffleStr


subroutine shuffleOhe(input, alphabetSize, length, kmerSize, numShuffles, seed, output)
    ! numShuffles k-let-preserving shuffles of a one-hot-encoded sequence.
    !   input:  (alphabetSize, length). Nonzero = hot. A column may have any number of hot
    !           letters, including none (an N). Each distinct column is one letter.
    !   output: (alphabetSize, length, numShuffles), entries 0 or 1.
    ! Each column is packed into one byte (bit a-1 = letter a), so alphabetSize <= 8.
    use iso_c_binding, only: c_int8_t, c_int64_t
    use ushuffle_core, only: shuffle_symbols
    implicit none
    !f2py threadsafe
    integer, intent(in) :: alphabetSize
    !f2py check(alphabetSize <= 8) alphabetSize
    integer, intent(in) :: length
    integer(kind=1), intent(in) :: input(alphabetSize, length)
    integer, intent(in) :: kmerSize
    integer, intent(in) :: numShuffles
    !f2py check(numShuffles >= 0) numShuffles
    integer(c_int64_t), intent(in) :: seed
    integer(kind=1), intent(out) :: output(alphabetSize, length, numShuffles)
    integer(c_int8_t), allocatable :: packed(:), shuffled(:, :)   ! heap, not stack
    integer :: pos, letter, s

    allocate(packed(length), shuffled(length, numShuffles))
    packed = 0
    do pos = 1, length
        do letter = 1, alphabetSize
            if (input(letter, pos) /= 0) packed(pos) = ibset(packed(pos), letter - 1)
        end do
    end do
    call shuffle_symbols(packed, kmerSize, seed, shuffled)
    do s = 1, numShuffles
        do pos = 1, length
            do letter = 1, alphabetSize
                output(letter, pos, s) = merge(1_c_int8_t, 0_c_int8_t, &
                                               btest(shuffled(pos, s), letter - 1))
            end do
        end do
    end do
end subroutine shuffleOhe


subroutine xoshiroDraws(state, n, draws)
    ! Test hook: n outputs of xoshiro128** started from an explicit state (four 32-bit words
    ! in [0, 2**32), not all zero). Lets the tests check the generator against the
    ! reference algorithm.
    use iso_c_binding, only: c_int64_t
    use ushuffle_core, only: rng_t, rng_next
    implicit none
    integer(c_int64_t), intent(in) :: state(4)
    integer, intent(in) :: n
    !f2py check(n >= 0) n
    integer(c_int64_t), intent(out) :: draws(n)
    type(rng_t) :: rng
    integer :: i
    rng%s = state
    do i = 1, n
        draws(i) = rng_next(rng)
    end do
end subroutine xoshiroDraws

! Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.
