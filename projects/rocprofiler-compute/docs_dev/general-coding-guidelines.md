## General guidelines
- Prefer groupping functions into classes with clear separation of public and private methods.
- Prefer smaller number of input parameters for functions and methods (rule of thumb is up to 3).
- Prefer clear naming for classes, functions and methods instead of comments. 
    - For variables prefer the longer names the larger the visibility scope. For example class members should have more explanatory naming compared to local variable.
    - For functions, classes and methods prefer the longer names the shorter the visibility scope. For example private methods could have more descriptive names as they won't be used in many places.
- Don't use global variables.
- Inheritance could be used only for inheriting interface from interface or implementaiton from interface. Never inherit implementation from implementation.


## Error handling
- Use exceptions.
- In unit tests check error by catching exception instead of by error message.
- Define exceptions for a class nearby this class (either same file or same module).
- Inherit exceptions from default exception types:
    - Python: `RuntimeError`, `ValueError`, etc.
    - C++: `std::runtime_error`, `std::logic_error`, etc.
- Use exception type to communicate the problem and exception text to communicate additional debug information.
- Limit number of places where you "catch" the exception. Catch it only if you can process it in some meaningful way.
- Show user-visible message only by exception type.






