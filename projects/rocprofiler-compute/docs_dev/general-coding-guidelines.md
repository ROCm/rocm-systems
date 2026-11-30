## General guidelines
- Prefer groupping functions into classes with clear separation of public and private methods.
- Prefer smaller number of input parameters for functions and methods (rule of thumb is up to 3).
- Prefer clear and verbose naming for classes, functions and methods instead of comments:
    - For variables prefer the longer names the larger the visibility scope. For example class members should have more explanatory naming compared to local variable.
    - For functions, classes and methods prefer the longer names the shorter the visibility scope. For example private methods could have more descriptive names as they won't be used in many places.
- Don't use global variables.
- Inheritance could be used only for inheriting interface from interface or implementaiton from interface. Never inherit implementation from implementation.


## Error handling
- Use exceptions.
- Name exception based on the reason of its being thrown, not by who throws it.
- Inherit exception from one of the stadard exception types which is the most close semantically:
    - Python: `RuntimeError`, `ValueError`, etc.
    - C++: `std::runtime_error`, `std::logic_error`, etc.
- Limit number of places where you `catch` or `except` the exception. Catch it only if you can process it in some meaningful way.
- In unit tests check error by catching exception instead of by parsing error message.
- Define exceptions for a class local to this class (either same file or same module).
- Use exception type to communicate the problem and exception text to communicate additional debug information.
- Don't use `try-catch` and `try-except` to mute exceptions.
- Don't use exceptions to alter a normal application flow. Use exceptions only for exceptional situations.
- Don't catch exception to free up resources. Use RAII instead. 
- Show user-visible message only by exception type.
```python
try:
    foo()
except DispatchCorrelationError as e:
    print(e) # BAD: don't show exception message as a user error.
```

```python
try:
    foo()
except DispatchCorrelationError as e:
    print(f"Failed to correlate dispatches for workload. Details: {e}")

```






