# Module D1: Task Tracking and Execution Management

## 1. Introduction

Module D1 is responsible for managing the lifecycle of tasks in the
Multi-Agent Research Lab project. It acts as the task tracking and
execution management component of the multi-agent system.

The primary responsibility of this module is to ensure that tasks are
executed only when their required conditions are satisfied, their
dependencies are resolved, and sufficient execution resources are
available.

D1 maintains task statuses, validates task preconditions, manages
execution attempts, handles task failures, and updates the shared
project state after task execution.

It also coordinates with other modules, particularly D3 and Module E, to
support task routing and execution.

## 2. Objectives of Module D1

The main objectives of Module D1 are:

1.  **Task Management:** Maintain and manage the list of tasks available
    in the system.
2.  **Precondition Validation:** Check whether the required conditions
    for executing a task are satisfied.
3.  **Dependency Management:** Prevent tasks from executing before their
    dependent tasks are completed.
4.  **Execution Control:** Identify tasks that are ready for execution
    and manage their execution lifecycle.
5.  **Retry Management:** Handle failed tasks while respecting their
    maximum retry limits.
6.  **State Management:** Update task statuses and shared facts based on
    execution results.
7.  **Budget Validation:** Ensure that tasks have sufficient available
    execution budget.
8.  **Action Coordination:** Provide information about allowed actions
    and eligible tasks to the routing component.

## 3. Architecture and Working of Module D1

Module D1 operates on the shared `LabState` maintained by the overall
multi-agent system.

It primarily works with the following information:

-   **Facts:** Information and conditions currently available in the
    system.
-   **Tasks:** Collection of tasks that need to be executed.
-   **Budget:** Remaining execution resources available for task
    execution.

D1 reads this information, evaluates task eligibility, and provides the
necessary updates to the shared state.

### Overall Workflow

The working process of D1 can be divided into the following stages:

**Stage 1: Reading the Shared State**

D1 receives the current `LabState` and retrieves the available facts,
tasks, and remaining execution budget.

**Stage 2: Task Validation**

Each task is checked against its preconditions, current status, maximum
execution attempts, and budget requirements.

**Stage 3: Identifying Ready Tasks**

Tasks satisfying all execution requirements are identified and made
available for further processing.

**Stage 4: Coordination with D3**

The eligible tasks and allowed actions are provided to the routing
component. D3 uses this information to determine the appropriate
execution route.

**Stage 5: Task Execution**

The selected task is marked as running and passed to Module E for
execution.

**Stage 6: Updating Execution Results**

After execution, D1 updates the task status and applies the resulting
effects to the shared state.

**Stage 7: Failure and Dependency Handling**

If a task fails, D1 manages its execution attempts and supports
requeuing when appropriate. Dependent tasks can also be reopened when
their prerequisites need to be executed again.

## 4. Task Lifecycle Management

One of the main responsibilities of D1 is maintaining the lifecycle of
individual tasks.

The module provides mechanisms for transitioning tasks between different
execution states.

The general lifecycle is:

`Pending → Ready → Running → Completed / Failed`

The meaning of these states is:

  -----------------------------------------------------------------------
  State                               Description
  ----------------------------------- -----------------------------------
  Pending                             Task is waiting for its execution
                                      conditions to be satisfied.

  Ready                               All required conditions are
                                      satisfied, and the task can be
                                      considered for execution.

  Running                             Task has been selected and
                                      execution has started.

  Completed                           Task has been successfully
                                      executed.

  Failed                              Task execution has failed.
  -----------------------------------------------------------------------

D1 ensures that task state transitions are reflected in the shared
project state so that other modules can make decisions using the latest
execution information.

## 5. Preconditions and Dependency Validation

Before allowing a task to execute, D1 checks whether its required
preconditions are satisfied.

A task may require certain facts to be present and true before
execution.

For example, a task that generates a research report may require:

-   Research data to be available.
-   The analysis task to have been completed.
-   Sufficient execution budget to be available.

If any required condition is missing or unsatisfied, the task is
considered blocked.

The `blocked_reasons()` function identifies the reasons preventing a
task from being executed.

The checks include:

1.  Missing or unsatisfied preconditions.
2.  Maximum execution attempts already reached.
3.  Invalid or insufficient execution budget.

This mechanism prevents the system from executing tasks prematurely or
under invalid conditions.

## 6. Task Selection and Refreshing

D1 provides mechanisms to identify executable tasks and refresh their
availability based on the latest shared state.

The `ready_tasks()` function identifies tasks that satisfy the execution
requirements.

The `refresh_tasks()` function refreshes task information and
eligibility based on the current state.

This ensures that changes in facts, dependencies, and execution
conditions are reflected when determining which tasks can proceed.

## 7. Task Execution Management

Once a task is selected for execution, D1 manages its execution state.

The `start_task()` function marks the selected task as running and
prepares the corresponding state update.

After execution, the `finish_task()` function processes the execution
result.

It handles the following responsibilities:

-   Updating the task's final execution status.
-   Recording the execution outcome.
-   Updating task-related information.
-   Applying the effects of successful execution to the shared facts.
-   Recording failure information when execution is unsuccessful.

This ensures that the task tracker remains synchronized with the actual
execution results.

## 8. Retry and Failure Management

Task execution may fail because of unavailable resources, unsuccessful
execution, or unsatisfied runtime requirements.

To handle such situations, D1 implements bounded retry management.

Each task maintains execution-attempt information, including:

-   Current number of attempts.
-   Maximum permitted attempts.
-   Execution error information.

The `requeue_task()` function supports putting a task back into the
execution workflow when another attempt is permitted.

The retry mechanism prevents unlimited execution attempts by checking
the configured maximum-attempt limit.

If the maximum number of attempts has been reached, the task is
prevented from being selected for further execution through the normal
eligibility checks.

## 9. Dependent Task Reopening

D1 also provides functionality for managing dependencies when previously
completed tasks need to be executed again.

The `reopen_tasks()` function supports reopening dependent tasks when an
upstream task or its results need to be refreshed.

For example, consider the following dependency:

`Task A → Task B → Task C`

Here:

-   Task B depends on Task A.
-   Task C depends on Task B.

If Task A needs to be executed again, the results of Task B and Task C
may no longer be valid.

D1 supports reopening dependent tasks so that the execution workflow can
account for the updated results.

This helps maintain consistency between dependent tasks and prevents the
system from relying on outdated execution results.

## 10. Action and Routing Support

D1 works with the routing component (D3) to determine which actions and
tasks can be considered for execution.

It provides the following functionality:

**`allowed_actions()`**

Determines the actions permitted under the current execution conditions.

**`eligible_tasks_for_action()`**

Identifies the tasks eligible for a particular action.

**`route_task()`**

Supports routing a selected task to its appropriate execution
destination.

This separation allows D1 to manage task eligibility and execution state
while D3 handles the routing decisions within the overall workflow.

## 11. Main Functions and Responsibilities

The following table summarizes the major functions implemented in D1.

  -----------------------------------------------------------------------
  Function                            Responsibility
  ----------------------------------- -----------------------------------
  `_tasks()`                          Retrieves and manages the task
                                      collection from the shared state.

  `blocked_reasons()`                 Identifies why a task cannot
                                      currently execute.

  `ready_tasks()`                     Identifies tasks that satisfy
                                      execution requirements.

  `refresh_tasks()`                   Refreshes task information and
                                      execution eligibility.

  `start_task()`                      Marks a selected task as running.

  `finish_task()`                     Processes execution results and
                                      updates task status and effects.

  `requeue_task()`                    Supports retrying a task when
                                      permitted.

  `reopen_tasks()`                    Reopens dependent tasks when
                                      required.

  `allowed_actions()`                 Determines the actions allowed
                                      under current conditions.

  `eligible_tasks_for_action()`       Identifies tasks eligible for an
                                      action.

  `route_task()`                      Supports routing a task to the
                                      appropriate execution destination.
  -----------------------------------------------------------------------

## 12. Integration with Other Modules

D1 is integrated into the overall Multi-Agent Research Lab architecture
and interacts with other components through the shared state and task
execution workflow.

### Integration with LabState

D1 uses the shared `LabState` as its primary source of task and
execution information.

It reads and updates relevant information, including:

-   `facts`
-   `tasks`
-   `budget_left`

This enables different modules to work with consistent task and
execution information.

### Integration with D3

D1 provides task eligibility and allowed-action information to D3.

D3 uses this information to make routing decisions and determine which
task should proceed through the workflow.

### Integration with Module E

Module E is responsible for executing the selected task.

D1 prepares the task for execution by updating its status and
coordinates the execution workflow.

Once Module E returns the execution result, D1 processes the result and
updates the shared state accordingly.

### Overall Integration

The interaction can be summarized as:

`LabState → D1 (Task Validation) → D3 (Routing) → D1 (Task Start) → Module E (Execution) → D1 (Result Processing) → Updated LabState`

This interaction ensures that task tracking, routing, execution, and
state updates remain coordinated throughout the multi-agent workflow.

## 13. Testing and Validation

The standalone implementation of D1 was tested to validate its core
functionality.

The initial standalone test suite included 11 passing tests.

The testing covered the following areas:

1.  Task precondition validation.
2.  Identification of blocked tasks.
3.  Identification of ready tasks.
4.  Task status management.
5.  Execution-attempt and retry-limit handling.
6.  Task requeuing.
7.  Dependent task reopening.
8.  Allowed-action identification.
9.  Task eligibility for actions.
10. Task routing.
11. Execution-result and state-update handling.

Following standalone validation, D1 was integrated into the overall
project workflow with the other modules.

## 14. Conclusion

Module D1 provides the task tracking and execution management
functionality required by the Multi-Agent Research Lab project.

It ensures that tasks are executed only when their preconditions and
execution requirements are satisfied. It also manages task status
transitions, execution attempts, failures, dependencies, and state
updates.

Through its integration with D3 and Module E, D1 connects task
management with routing and actual task execution.

Overall, Module D1 helps maintain an organized, controlled, and
consistent task execution workflow within the multi-agent system.
