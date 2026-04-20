# %%
import math as math
import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as sci

pi = math.pi
e = math.e

###start code that must be changed for each problem ######
#Define problem
#-u'' = f, (a,b), u(a)=u(b)=0

a = 2 #start of interval
b = 4 #end of interval

f = lambda x: ((pi)**2)*np.sin(pi*x) #function 
f_title = "pi^2*sin(pi*x)" #string represtenting the function f for graph title
g = lambda x: np.sin(pi*x) #exact solution for comparison
g_der = lambda x: pi*np.cos(pi*x) #derivative of the exact solution for error calculation


N = [2,4,8,16,32] # n values (number of intervals)
h_list = np.zeros(len(N)) # h values (mesh size, 1/n)
for i in range(len(N)):
    h_list[i] = 1/N[i]
L2_vals = np.zeros(len(N))
H1_vals = np.zeros(len(N))

###end code that must be edited for each problem #######
for s in range(len(N)):
    n = N[s]
    h = 1/n #mesh size
    #print problem information
    print('a='+ str(a) + ', b='+ str(b))
    print('n=' + str(n) + ', h='+ str(h))
    print('-u\'\' = ' + f_title)

    mesh = np.linspace(a,b,n+1) #returns an array of equally spaced values in the interval [a,b], with the first entry being a, and the last entry being b

    #we are using the hat functions (denoted phi i) as our basis functions (with i in {1,2,...,n-1})
    #phi i (x) = { (x-x(i-1))/h if x(i-1)<=x<x(i), (x(i+1)-x)/h if x(i)<=x<x(i+1), 0 otherwise)
    #goal will be to solve Ax=b, where A is the stiffness matrix, b is the load vector, and x is the coefficent vector for our approximation u = sum i=0:n-1 ci phi i (x)

    #intialize stiffness matrix
    stiff = np.zeros((n-1,n-1)) #creates and n-1 by n-1 matrix filled with zeros

    #assign 2/h to the diagonal of the stiffness matrix (valid for -u'' model)
    for i in range(n-1):
        stiff[i,i] = 2/h
    #assign -1/h to the super and subdiagonals of the stiffness matrix (valid for -u'' model)
    for i in range(n-2):
        stiff[i,i+1] = -1/h
        stiff[i+1,i] = -1/h

    #intialize the load vector 
    load = np.zeros((n-1,1))
    #bi = int(0:1)(f*phi i)dx
    #use the piecewise definition of phi i
    #caculates (f,phi i) for i = 1 through n-1
    for i in range(1,n):
        local_load_1 = sci.quad(lambda t: f(t)*((t-mesh[i-1])/h),mesh[i-1],mesh[i]) 
        local_load_2 = sci.quad(lambda t: f(t)*((mesh[i+1]-t)/h),mesh[i],mesh[i+1])
        load[i-1,0] = local_load_1[0] + local_load_2[0] #assigns the value returned by the integral to the corresponding position in the load vector (needed because quad returns a tuple with the integral value and other information)

    #solve for ui's
    x = np.linalg.solve(stiff,load) #solves the system
    uh = np.zeros(n-1)
    for i in range(n-1):
        uh[i] = x[i,0] #adjusts from a 2d array to a 1d array


    uh = np.insert(uh, 0, 0) #adds u0 = 0 to solution array based on boundary condition
    uh = np.append(uh, 0) #adds un = 0 to solution array based on boundary condition

    #error comparison
    #||uh-u||
    L2_error = 0
    L2_error_sq = 0
    H1_error = 0
    H1_error_sq = 0

    for i in range(n):
        #create local uh, linear interpolation (x_i,x_(i+1))
        local_uh = lambda x: ((uh[i+1]-uh[i])/(mesh[i+1]-mesh[i]))*(x-mesh[i])+uh[i]
        local_uh_der = lambda x: (uh[i+1]-uh[i])/(mesh[i+1]-mesh[i])

        #L2 error
        local_L2_error_sq = sci.quad(lambda t: (local_uh(t)-g(t))**2, mesh[i], mesh[i+1])
        L2_error_sq += local_L2_error_sq[0]

        #H1 error
        local_h1_der_part_sq = sci.quad(lambda t: (local_uh_der(t)-g_der(t))**2, mesh[i], mesh[i+1])
        H1_error_sq += local_L2_error_sq[0] + local_h1_der_part_sq[0]

    L2_error = math.sqrt(L2_error_sq)
    L2_vals[s] = L2_error
    H1_error = math.sqrt(H1_error_sq)
    H1_vals[s] = H1_error

    #print(u)
    #print(stiff)
    #print(load)
    #print(mesh)
    print(L2_error)
    print(H1_error)

    #plot the approximate solution
    plt.figure()
    x_vals = np.linspace(a,b,100)
    plt.plot(x_vals,g(x_vals), label='u exact') #plot exact solution
    plt.plot(mesh,uh, label='u approximate') #plot approximate solution
    plt.xlabel(("x in (" + str(a) + ", " + str(b)+ ")"))
    plt.ylabel("y")
    plt.title(("-u\'\' = " + str(f_title) + " with n = " + str(n)))
    plt.figtext(0.1,0,("L2 error: " + str(L2_error) + ", H1 error: " + str(H1_error)),wrap = True, fontsize = 10, 
                bbox ={'facecolor':'grey', 
                    'alpha':0.3, 'pad':1})
    plt.legend()
    plt.show()

print(L2_vals)
print(H1_vals)

#norm error plot
plt.figure()
plt.plot(N,L2_vals, label='L2 error')
plt.plot(N,H1_vals, label='H1 error')
plt.yscale('log')
plt.ylabel('norm error')
plt.xscale('log')
plt.xlabel('n (number of segments)')
plt.title("H1 and L2 Error (Log Scale)")
#norm convergence rates
#Fitting linear polynomial with log of error and stepsizes h
L2_conv = np.polyfit((np.log(h_list)),((np.log(L2_vals))),1) # L2 error ~ C * h^L2_conv[0]
H1_conv = np.polyfit((np.log(h_list)),((np.log(H1_vals))),1) # H1error ~ C * h^H1_conv[0]
plt.figtext(0.2,0.2, ("L2 error rate of convergence: \n    " + str(L2_conv[0]) + ", \nH1 error rate of convergence: \n    " + str(H1_conv[0])),wrap = True, fontsize = 10, 
            bbox ={'facecolor':'grey', 
                   'alpha':0.3, 'pad':5})
plt.legend()
plt.show()