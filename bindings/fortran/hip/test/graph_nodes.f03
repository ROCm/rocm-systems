!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
!
! SPDX-License-Identifier: MIT
!
! Permission is hereby granted, free of charge, to any person obtaining a copy
! of this software and associated documentation files (the "Software"), to deal
! in the Software without restriction, including without limitation the rights
! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
! copies of the Software, and to permit persons to whom the Software is
! furnished to do so, subject to the following conditions:
!
! The above copyright notice and this permission notice shall be included in
! all copies or substantial portions of the Software.
!
! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
! THE SOFTWARE.
!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!!!!!!!!!!!!!!
! HIP runtime graphs built from explicit nodes (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/HIP/en/latest/
!
! Builds a graph by hand rather than by stream capture: two 1-D memcpy nodes
! (H2D then D2H) linked with an explicit dependency, then instantiated and
! launched. Exercises hipGraphCreate, hipGraphAddMemcpyNode1D,
! hipGraphAddDependencies, hipGraphGetNodes (count-only query with nodes
! omitted, then into a larger buffer), hipGraphInstantiate, hipGraphLaunch,
! hipGraphExecDestroy and hipGraphDestroy.
!!!!!!!!!!!!!!
!
program graph_nodes
  use iso_c_binding
  use hip

  implicit none

  integer(c_int), parameter :: n = 256
  real(c_double), target :: hsrc(n), hdst(n)
  type(c_ptr) :: graph = c_null_ptr, gexec = c_null_ptr, errnode = c_null_ptr
  type(c_ptr) :: stream = c_null_ptr, dptr = c_null_ptr
  type(c_ptr) :: nodeH2D = c_null_ptr, nodeD2H = c_null_ptr
  integer(c_size_t) :: numnodes
  type(c_ptr) :: nodes_out(8)   ! capacity buffer for hipGraphGetNodes
  integer(c_size_t) :: nbytes
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'hip graph_nodes' (Fortran 2003 interfaces) - "

  nbytes = int(n, c_size_t) * 8
  do i = 1, n
     hsrc(i) = real(i, c_double)
  end do
  hdst = 0.0d0

  call hipCheck(hipSetDevice(0))
  call hipCheck(hipMalloc(dptr, nbytes))
  call hipCheck(hipStreamCreate(stream))
  call hipCheck(hipGraphCreate(graph, 0))

  ! Two 1-D memcpy nodes, initially without dependencies.
  call hipCheck(hipGraphAddMemcpyNode1D(nodeH2D, graph, numDependencies=0_c_size_t, &
                                        dst=dptr, src=c_loc(hsrc(1)), count=nbytes, myKind=hipMemcpyHostToDevice))
  call hipCheck(hipGraphAddMemcpyNode1D(nodeD2H, graph, numDependencies=0_c_size_t, &
                                        dst=c_loc(hdst(1)), src=dptr, count=nbytes, myKind=hipMemcpyDeviceToHost))

  ! Make the device->host copy depend on the host->device copy.
  call hipCheck(hipGraphAddDependencies(graph, [nodeH2D], [nodeD2H], 1_c_size_t))

  ! Count-only query: nodes omitted, i.e. NULL.
  numnodes = 12345
  call hipCheck(hipGraphGetNodes(graph, numNodes=numnodes))
  if (numnodes /= 2) then
     write(*,*) "FAILED! count-only graph node count = ", numnodes, " (expected 2)"
     call exit(1)
  end if

  ! Into a larger buffer: numnodes is the capacity on entry, the count on return.
  numnodes = size(nodes_out, kind=c_size_t)
  nodes_out = c_null_ptr
  call hipCheck(hipGraphGetNodes(graph, nodes_out, numnodes))
  if (numnodes /= 2) then
     write(*,*) "FAILED! graph node count = ", numnodes, " (expected 2)"
     call exit(1)
  end if
  if (.not. (c_associated(nodes_out(1)) .and. c_associated(nodes_out(2)))) then
     write(*,*) "FAILED! hipGraphGetNodes returned a null node"
     call exit(1)
  end if

  ! Instantiate and launch.
  call hipCheck(hipGraphInstantiate(gexec, graph, errnode, c_null_ptr, 0_c_size_t))
  call hipCheck(hipGraphLaunch(gexec, stream))
  call hipCheck(hipStreamSynchronize(stream))

  do i = 1, n
     if (hdst(i) /= hsrc(i)) then
        write(*,*) "FAILED! hdst(", i, ") = ", hdst(i), " expected ", hsrc(i)
        call exit(1)
     end if
  end do

  call hipCheck(hipGraphExecDestroy(gexec))
  call hipCheck(hipGraphDestroy(graph))
  call hipCheck(hipFree(dptr))
  call hipCheck(hipStreamDestroy(stream))

  write(*,*) "PASSED!"

end program graph_nodes
