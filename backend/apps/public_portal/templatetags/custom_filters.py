from django import template

register = template.Library()

@register.filter
def replace(value, arg):
    """
    Replaces all occurrences of the first character in arg with the second character in arg.
    Usage: {{ value|replace:"_, " }}
    Note: For simplicity, we just split by comma.
    """
    if not value or not arg:
        return value
    
    # Split the arg into target and replacement
    # Usage: {{ value|replace:"_, " }}
    parts = arg.split(',')
    if len(parts) != 2:
        return value
        
    target, replacement = parts[0], parts[1]
    return value.replace(target, replacement)
