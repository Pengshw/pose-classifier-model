import time
from fastapi import FastAPI, HTTPException
class ResponseFormatter:
    @staticmethod
    def send_ok(resp):
        """
        Formats the response data into a standard structure.
        :param resp: The data to be included in the response.
        :return: A dictionary containing the formatted response.
        """
           
        return {
            "data": resp,
            "success": True,
            "timeStamp": time.time(),
            "violations": None
        }
    

    @staticmethod
    def send_error(error_message):
        """
        Formats the error response data into a standard structure.
        :param error_message: The error message to be included in the response.
        :param status_code: The HTTP status code for the response.
        :return: A dictionary containing the formatted error response.
        """
        return {
            "detail":{
                "data": None,
                "success": False,
                "timeStamp": time.time(),
                "violations": error_message
            }
        }
