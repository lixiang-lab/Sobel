/**
   This file is part of SobelGPU_5x5. (https://github.com/changqiong/SobelGPU_5x5.git).

   Copyright (c) 2025 Qiong Chang.

   SobelGPU_5x5 is free software: you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   any later version.

   SobelGPU_5x5 is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with SobelGPU_5x5.  If not, see <http://www.gnu.org/licenses/>.
**/

#ifndef _MAIN0_H_
#define _MAIN0_H_

void sobel_kernel(unsigned char *data,unsigned char *G_result,unsigned char *G_x,unsigned char *G_y,unsigned char *G_d1,unsigned char *G_d2,int W,int H);

#endif  
