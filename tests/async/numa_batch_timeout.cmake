# These tests exercise synchronous calls that can deadlock on a full arena.
# The discovery list is absent until the async_tbb test binary is built.
if(uni20_async_tbb_tests_TESTS)
  set_tests_properties(
    TbbNumaScheduler.NestedBatchesReuseTheCallingArena
    TbbNumaScheduler.BatchFromPlacedCoroutineKeepsItsNode
    TbbNumaScheduler.NestedTaskPlacement
    TbbNumaScheduler.NestedBatchItemsWaitForScheduledChildren
    TbbNumaScheduler.RoundRobinBatchItemsWaitForScheduledChildren
    TbbNumaScheduler.ChildAndResumedParentKeepTheirArena
    PROPERTIES TIMEOUT 20
  )
endif()
